"""Quantifie un GRU ou un CNN 1D en int8 et l'exporte pour l'ESP32.

    CNN 1D (models/mlp.pt, modèle embarqué)  -> esp32_cnn/cnn_model.h + selftest.h
    GRU    (models/gru/mlp.pt)               -> esp32_gru/gru_model.h + selftest.h

Quantification « poids seuls » : chaque ligne de chaque matrice (pour une convolution : chaque filtre)
devient des int8 avec une échelle float (w ≈ q × échelle, échelle = max|ligne| / 127).
Les biais et les calculs restent en float. Le script compare ensuite, sur le test du dataset,
le modèle float et le modèle quantifié.

Il écrit aussi selftest.h : une fenêtre du test et les probabilités attendues, que l'ESP32
recalcule au démarrage pour vérifier que son inférence donne le même résultat.

Usage :
    python export_esp32.py                              # CNN 1D
    python export_esp32.py --model models/gru/mlp.pt    # GRU
    ... --check-c   # compile l'inférence C avec gcc et la compare au Python sur tout le test
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from MLP import load_windows  # noqa: E402
from nets import build  # noqa: E402


def quantize(w: torch.Tensor):
    """int8 symétrique par ligne (première dimension)."""
    w2 = w.reshape(w.shape[0], -1)
    scale = w2.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    q = torch.round(w2 / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale, (q.float() * scale[:, None]).reshape(w.shape)


def c_array(ctype, name, values, per_line=24):
    vals = [str(int(v)) if ctype == "int8_t" else f"{float(v):.9g}f" for v in values]
    lines = [", ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line)]
    return f"static const {ctype} {name}[{len(vals)}] = {{\n  " + ",\n  ".join(lines) + "\n};\n"


# ---------------------------------------------------------------- GRU
def export_gru(model, ck):
    window, pool, H = ck["window"], ck["pool"], ck["hidden"][0]
    if len(ck["hidden"]) != 1:
        raise SystemExit("Seul un GRU à une couche est exportable.")
    sd = model.state_dict()
    qm, header = {}, []
    for key, src, bias in (("ih", "gru.weight_ih_l0", "gru.bias_ih_l0"), ("hh", "gru.weight_hh_l0", "gru.bias_hh_l0"), ("fc", "head.1.weight", "head.1.bias")):
        q, s, wd = quantize(sd[src])
        qm[f"w_{key}"], qm[f"b_{key}"] = wd, sd[bias]
        K = key.upper()
        header += [c_array("int8_t", f"GRU_W_{K}", q.flatten().tolist()), c_array("float", f"GRU_S_{K}", s.tolist()), c_array("float", f"GRU_B_{K}", sd[bias].tolist())]

    def forward(x):
        """Même calcul que gru_infer.h (poids déquantifiés), sur des fenêtres déjà z-scorées."""
        x = x.view(x.shape[0], window, 6)
        x = F.avg_pool1d(x.transpose(1, 2), pool, pool).transpose(1, 2)
        h = torch.zeros(x.shape[0], H)
        for t in range(x.shape[1]):
            gi = x[:, t] @ qm["w_ih"].T + qm["b_ih"]
            gh = h @ qm["w_hh"].T + qm["b_hh"]
            r = torch.sigmoid(gi[:, :H] + gh[:, :H])
            z = torch.sigmoid(gi[:, H : 2 * H] + gh[:, H : 2 * H])
            n = torch.tanh(gi[:, 2 * H :] + r * gh[:, 2 * H :])
            h = (1 - z) * n + z * h
        return h @ qm["w_fc"].T + qm["b_fc"]

    defines = f"#define GRU_WINDOW {window}\n#define GRU_POOL {pool}\n#define GRU_HIDDEN {H}\n"
    desc = f"GRU {H} cellules, {window} échantillons à 100 Hz -> {window // pool} pas"
    return header, defines, forward, desc


# ---------------------------------------------------------------- CNN 1D
def export_cnn(model, ck):
    window = ck["window"]
    convs = [m for m in model.features if isinstance(m, nn.Conv1d)]
    fc = model.head[1]
    qconvs, header, table = [], [], []
    length, buf = window, 0
    for i, c in enumerate(convs):
        q, s, wd = quantize(c.weight.data)
        qconvs.append((wd, c.bias.data, c.kernel_size[0]))
        header += [c_array("int8_t", f"CNN_W{i}", q.flatten().tolist()), c_array("float", f"CNN_S{i}", s.tolist()), c_array("float", f"CNN_B{i}", c.bias.data.tolist())]
        table.append(f"  {{{c.in_channels}, {c.out_channels}, {c.kernel_size[0]}, CNN_W{i}, CNN_S{i}, CNN_B{i}}}")
        buf = max(buf, c.out_channels * length)
        if i < len(convs) - 1:
            length //= 2
    q, s, wfc = quantize(fc.weight.data)
    header += [c_array("int8_t", "CNN_W_FC", q.flatten().tolist()), c_array("float", "CNN_S_FC", s.tolist()), c_array("float", "CNN_B_FC", fc.bias.data.tolist())]
    header.append("typedef struct { int in, out, k; const int8_t *w; const float *s; const float *b; } CnnLayer;\n"
                  f"static const CnnLayer CNN_LAYERS[CNN_N_LAYERS] = {{\n" + ",\n".join(table) + "\n};\n")

    def forward(x):
        """Même calcul que cnn_infer.h (poids déquantifiés), sur des fenêtres déjà z-scorées."""
        x = x.view(x.shape[0], window, 6).transpose(1, 2)
        for i, (w, b, k) in enumerate(qconvs):
            x = F.relu(F.conv1d(x, w, b, padding=k // 2))
            if i < len(qconvs) - 1:
                x = F.max_pool1d(x, 2)
        return x.mean(dim=2) @ wfc.T + fc.bias.data

    defines = (f"#define CNN_WINDOW {window}\n#define CNN_N_LAYERS {len(convs)}\n#define CNN_FEATURES {convs[-1].out_channels}\n"
               f"#define CNN_BUF {buf}   // plus grande sortie de convolution (canaux x pas)\n")
    desc = f"CNN 1D, filtres {' -> '.join(str(c.out_channels) for c in convs)}, {window} échantillons à 100 Hz"
    return header, defines, forward, desc


EXPORTS = {"gru": ("GRU", "esp32_gru", export_gru), "cnn": ("CNN", "esp32_cnn", export_cnn)}


def accuracy(logits, y):
    return (logits.argmax(1) == y).float().mean().item()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "mlp.pt")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "dataset")
    ap.add_argument("--check-c", action="store_true", help="compile l'inférence C avec gcc et la compare au Python")
    args = ap.parse_args()

    ck = torch.load(args.model, weights_only=False)
    arch = ck.get("arch")
    if arch not in EXPORTS:
        raise SystemExit(f"Export possible pour un GRU ou un CNN 1D seulement (modèle : {arch}).")
    if ck.get("window_norm") != "zscore":
        raise SystemExit("Ce modèle n'a pas été entraîné sur le dataset du dépôt (z-score par fenêtre).")
    P, out_dir, export = EXPORTS[arch]
    out = ROOT / out_dir
    labels = ck["labels"]
    model = build(arch, 6, ck["window"], ck["hidden"], len(labels), 0.0, ck.get("pool") or 3)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    header, defines, qforward, desc = export(model, ck)

    # comparaison float / int8 sur le test (fenêtres déjà z-scorées par make_repo_dataset.py)
    test = load_windows(args.data, ck["window"], ck["channels"])["test"]
    li = {l: i for i, l in enumerate(labels)}
    x = torch.tensor([it[2] for it in test], dtype=torch.float32)
    y = torch.tensor([li[it[1]] for it in test])
    with torch.no_grad():
        lf = model(x)
        lq = qforward(x)
    agree = (lf.argmax(1) == lq.argmax(1)).float().mean().item()
    sd = model.state_dict()
    n_w = sum(v.numel() for k, v in sd.items() if "weight" in k)
    n_rows = sum(v.shape[0] for k, v in sd.items() if "weight" in k)
    n_b = sum(v.numel() for k, v in sd.items() if "bias" in k)
    print(f"{desc}, classes {labels}")
    print(f"Taille : float32 {4 * (n_w + n_b) / 1024:.1f} Ko -> int8 {(n_w + 4 * (n_b + n_rows)) / 1024:.1f} Ko")
    print(f"Test ({len(y)} fenêtres) : float {accuracy(lf, y):.1%} · int8 {accuracy(lq, y):.1%} · même prédiction {agree:.1%}")

    out.mkdir(exist_ok=True)
    names = ", ".join(f'"{l}"' for l in labels)
    (out / f"{arch}_model.h").write_text(
        f"// Généré par export_esp32.py : {desc}, quantifié en int8 (poids). À ne pas modifier à la main.\n"
        f"// Modèle : {args.model.relative_to(ROOT) if args.model.is_relative_to(ROOT) else args.model.name}, créé le {ck.get('created_at')}, "
        f"test float {accuracy(lf, y):.1%}, int8 {accuracy(lq, y):.1%}\n#pragma once\n#include <stdint.h>\n\n"
        f"{defines}#define {P}_CLASSES {len(labels)}\n"
        f"static const char *const {P}_LABELS[{P}_CLASSES] = {{{names}}};\n\n" + "\n".join(header),
        encoding="utf-8",
    )
    # auto-test : le z-score d'une fenêtre déjà z-scorée la redonne, donc une fenêtre du test convient
    k = next(i for i in range(len(y)) if lq[i].argmax() == y[i])
    probs = torch.softmax(lq[k], 0).tolist()
    (out / "selftest.h").write_text(
        "// Généré par export_esp32.py : fenêtre de test et probabilités attendues (vérifiées au démarrage).\n#pragma once\n"
        f"// fenêtre {test[k][0][1]} ({labels[y[k]]})\n"
        + c_array("float", "SELFTEST_WINDOW", test[k][2], per_line=12)
        + c_array("float", "SELFTEST_PROBS", probs)
        + f"#define SELFTEST_LABEL {int(y[k])}\n",
        encoding="utf-8",
    )
    print(f"Écrit : {out / f'{arch}_model.h'} et {out / 'selftest.h'}")

    if args.check_c:
        check_c(x, lq, out, arch, P)


def check_c(x, lq, out, arch, P):
    gcc = shutil.which("gcc")
    if not gcc:
        raise SystemExit("gcc introuvable : vérification C impossible.")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "in.txt").write_text("\n".join(" ".join(f"{v:.9g}" for v in row) for row in x.tolist()), encoding="utf-8")
        (d / "t.c").write_text(
            f'#include <stdio.h>\n#include "{arch}_infer.h"\nint main(void){{ static float w[{P}_WINDOW][6]; float p[{P}_CLASSES];\n'
            ' FILE *f = fopen("in.txt", "r");\n'
            f' for (;;) {{ for (int i = 0; i < {P}_WINDOW; i++) for (int c = 0; c < 6; c++) if (fscanf(f, "%f", &w[i][c]) != 1) return 0;\n'
            f'   {arch}_predict(w, p); for (int k = 0; k < {P}_CLASSES; k++) printf("%.7g ", p[k]); printf("\\n"); }} }}\n',
            encoding="utf-8",
        )
        subprocess.run([gcc, "-O2", "-I", str(out), "-o", str(d / "t.exe"), str(d / "t.c"), "-lm"], check=True)
        res = subprocess.run([str(d / "t.exe")], cwd=d, capture_output=True, text=True, check=True).stdout.split("\n")
    pc = torch.tensor([[float(v) for v in line.split()] for line in res if line.strip()])
    pq = torch.softmax(lq, 1)
    print(f"C (gcc) vs Python int8 : {len(pc)} fenêtres, écart max {(pc - pq).abs().max().item():.2e}, "
          f"même prédiction {(pc.argmax(1) == pq.argmax(1)).float().mean().item():.1%}")


if __name__ == "__main__":
    main()
