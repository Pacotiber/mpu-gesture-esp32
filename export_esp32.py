"""Quantifie le GRU de models/mlp.pt en int8 et l'exporte pour l'ESP32 (esp32_gru/gru_model.h).

Quantification « poids seuls » : chaque ligne de chaque matrice devient des int8 avec une échelle float
(w ≈ q × échelle, échelle = max|ligne| / 127). Les biais et les calculs restent en float.
Le script compare ensuite, sur le test du dataset, le modèle float et le modèle quantifié.

Il écrit aussi esp32_gru/selftest.h : une fenêtre du test et les probabilités attendues, que
l'ESP32 recalcule au démarrage pour vérifier que son inférence donne le même résultat.

Usage :
    python export_esp32.py
    python export_esp32.py --check-c   # compile gru_infer.h avec gcc et compare au Python sur tout le test
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from MLP import load_windows  # noqa: E402
from nets import build  # noqa: E402

OUT = ROOT / "esp32_gru"


def quantize(w: torch.Tensor):
    """int8 symétrique par ligne."""
    scale = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale


def c_array(ctype, name, values, per_line=24):
    vals = [str(int(v)) if ctype == "int8_t" else f"{float(v):.9g}f" for v in values]
    lines = [", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line)]
    return f"static const {ctype} {name}[{len(vals)}] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


def quant_forward(qm: dict, x: torch.Tensor, window: int, pool: int, hidden: int) -> torch.Tensor:
    """Même calcul que gru_infer.h (poids déquantifiés), sur un batch de fenêtres déjà z-scorées."""
    x = x.view(x.shape[0], window, 6)
    x = F.avg_pool1d(x.transpose(1, 2), pool, pool).transpose(1, 2)
    h = torch.zeros(x.shape[0], hidden)
    H = hidden
    for t in range(x.shape[1]):
        gi = x[:, t] @ qm["w_ih"].T + qm["b_ih"]
        gh = h @ qm["w_hh"].T + qm["b_hh"]
        r = torch.sigmoid(gi[:, :H] + gh[:, :H])
        z = torch.sigmoid(gi[:, H : 2 * H] + gh[:, H : 2 * H])
        n = torch.tanh(gi[:, 2 * H :] + r * gh[:, 2 * H :])
        h = (1 - z) * n + z * h
    return h @ qm["w_fc"].T + qm["b_fc"]


def accuracy(logits, y):
    return (logits.argmax(1) == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "mlp.pt")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "dataset")
    ap.add_argument("--check-c", action="store_true", help="compile l'inférence C avec gcc et la compare au Python")
    args = ap.parse_args()

    ck = torch.load(args.model, weights_only=False)
    if ck.get("arch") != "gru" or len(ck["hidden"]) != 1:
        raise SystemExit(f"Il faut un GRU à une couche (modèle : {ck.get('arch')}, couches {ck.get('hidden')}).")
    if ck.get("window_norm") != "zscore":
        raise SystemExit("Ce modèle n'a pas été entraîné sur le dataset du dépôt (z-score par fenêtre).")
    window, pool, H, labels = ck["window"], ck["pool"], ck["hidden"][0], ck["labels"]
    model = build("gru", 6, window, ck["hidden"], len(labels), 0.0, pool)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    sd = model.state_dict()

    qm, header = {}, []
    for key, src, bias in (("ih", "gru.weight_ih_l0", "gru.bias_ih_l0"), ("hh", "gru.weight_hh_l0", "gru.bias_hh_l0"), ("fc", "head.1.weight", "head.1.bias")):
        q, s = quantize(sd[src])
        qm[f"w_{key}"] = q.float() * s[:, None]
        qm[f"b_{key}"] = sd[bias]
        K = key.upper()
        header += [c_array("int8_t", f"GRU_W_{K}", q.flatten().tolist()), c_array("float", f"GRU_S_{K}", s.tolist()), c_array("float", f"GRU_B_{K}", sd[bias].tolist())]

    # comparaison float / int8 sur le test (fenêtres déjà z-scorées par make_repo_dataset.py)
    rows = load_windows(args.data, window, ck["channels"])
    test = rows["test"]
    li = {l: i for i, l in enumerate(labels)}
    x = torch.tensor([it[2] for it in test], dtype=torch.float32)
    y = torch.tensor([li[it[1]] for it in test])
    with torch.no_grad():
        lf = model(x)
        lq = quant_forward(qm, x, window, pool, H)
    agree = (lf.argmax(1) == lq.argmax(1)).float().mean().item()
    n_w = sum(v.numel() for k, v in qm.items() if k.startswith("w_"))
    n_b = sum(v.numel() for k, v in qm.items() if k.startswith("b_"))
    size_q = n_w + 4 * (n_b + sum(v.shape[0] for k, v in qm.items() if k.startswith("w_")))
    print(f"GRU {H} cellules, {window} échantillons à 100 Hz -> {window // pool} pas, classes {labels}")
    print(f"Taille : float32 {4 * (n_w + n_b) / 1024:.1f} Ko -> int8 {size_q / 1024:.1f} Ko")
    print(f"Test ({len(y)} fenêtres) : float {accuracy(lf, y):.1%} · int8 {accuracy(lq, y):.1%} · même prédiction {agree:.1%}")

    OUT.mkdir(exist_ok=True)
    names = ", ".join(f'"{l}"' for l in labels)
    (OUT / "gru_model.h").write_text(
        "// Généré par export_esp32.py : GRU quantifié en int8 (poids), à ne pas modifier à la main.\n"
        f"// Modèle : {args.model.name}, créé le {ck.get('created_at')}, test float {ck.get('test_accuracy') or 0:.1%}, "
        f"int8 {accuracy(lq, y):.1%}\n#pragma once\n#include <stdint.h>\n\n"
        f"#define GRU_WINDOW {window}\n#define GRU_POOL {pool}\n#define GRU_HIDDEN {H}\n#define GRU_CLASSES {len(labels)}\n"
        f"static const char *const GRU_LABELS[GRU_CLASSES] = {{{names}}};\n\n" + "\n".join(header),
        encoding="utf-8",
    )
    # auto-test : une fenêtre en unités brutes n'existe pas ici, mais le z-score d'une fenêtre déjà z-scorée la redonne
    k = next(i for i in range(len(y)) if lq[i].argmax() == y[i])
    probs = torch.softmax(lq[k], 0).tolist()
    (OUT / "selftest.h").write_text(
        "// Généré par export_esp32.py : fenêtre de test et probabilités attendues (vérifiées au démarrage).\n#pragma once\n"
        f"// fenêtre {test[k][0][1]} ({labels[y[k]]})\n"
        + c_array("float", "SELFTEST_WINDOW", test[k][2], per_line=12)
        + c_array("float", "SELFTEST_PROBS", probs)
        + f"#define SELFTEST_LABEL {int(y[k])}\n",
        encoding="utf-8",
    )
    print(f"Écrit : {OUT / 'gru_model.h'} et {OUT / 'selftest.h'}")

    if args.check_c:
        check_c(x, lq)


def check_c(x, lq):
    gcc = shutil.which("gcc")
    if not gcc:
        raise SystemExit("gcc introuvable : vérification C impossible.")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "in.txt").write_text("\n".join(" ".join(f"{v:.9g}" for v in row) for row in x.tolist()), encoding="utf-8")
        (d / "t.c").write_text(
            '#include <stdio.h>\n#include "gru_infer.h"\nint main(void){ static float w[GRU_WINDOW][6]; float p[GRU_CLASSES];\n'
            ' FILE *f = fopen("in.txt", "r");\n'
            ' for (;;) { for (int i = 0; i < GRU_WINDOW; i++) for (int c = 0; c < 6; c++) if (fscanf(f, "%f", &w[i][c]) != 1) return 0;\n'
            '   gru_predict(w, p); for (int k = 0; k < GRU_CLASSES; k++) printf("%.7g ", p[k]); printf("\\n"); } }\n',
            encoding="utf-8",
        )
        subprocess.run([gcc, "-O2", "-I", str(OUT), "-o", str(d / "t.exe"), str(d / "t.c"), "-lm"], check=True)
        out = subprocess.run([str(d / "t.exe")], cwd=d, capture_output=True, text=True, check=True).stdout.split("\n")
    pc = torch.tensor([[float(v) for v in line.split()] for line in out if line.strip()])
    pq = torch.softmax(lq, 1)
    print(f"C (gcc) vs Python int8 : {len(pc)} fenêtres, écart max {(pc - pq).abs().max().item():.2e}, "
          f"même prédiction {(pc.argmax(1) == pq.argmax(1)).float().mean().item():.1%}")


if __name__ == "__main__":
    main()
