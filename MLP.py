"""Entraîne (ou évalue) un réseau qui reconnaît les mouvements à partir des fenêtres IMU.

Trois architectures (définies dans nets.py), au choix avec --arch :
    mlp   la fenêtre aplatie dans des couches denses (défaut)
    cnn   CNN 1D : convolutions dans le temps sur les 6 canaux
    gru   réseau récurrent GRU qui lit la fenêtre pas à pas

Entrée : un dossier produit par acquisition/make_dataset.py
    windows_all.csv     fenêtres + split (train/test) + segment d'origine
    dataset_info.json   labels, taille de fenêtre, moyenne/écart-type par canal

Entraînement :
    uv run python MLP.py
    uv run python MLP.py --hidden 128 64 --epochs 500 --lr 5e-4
    uv run python MLP.py --arch cnn                  # filtres par défaut 32 64 64
    uv run python MLP.py --arch gru --hidden 64 64   # GRU à 2 couches

Évaluation d'un modèle déjà entraîné sur d'autres séances (toutes les fenêtres du dossier) :
    uv run python acquisition/make_dataset.py --sessions session_X --test-ratio 1 --out data/eval
    uv run python MLP.py --eval-only --data data/eval

Méthode :
  * normalisation par canal (ax..gz) avec les stats du train, les mêmes à appliquer sur l'ESP32 ;
  * validation = des répétitions entières prises dans le train (--val-ratio, jamais des
    fenêtres voisines du train), pour choisir la meilleure époque ;
  * le test n'est utilisé qu'une fois, à la fin, sur le meilleur modèle ;
  * les labels sont toujours comparés par leur nom (les id changent d'un dataset à l'autre).

Sorties (à côté de --out, défaut models/mlp.pt) :
    mlp.pt              poids PyTorch + labels + normalisation + architecture (quel que soit --arch)
    mlp_weights.json    les mêmes poids en JSON (test en direct du dashboard, export ESP32)
    mlp_report.json     résultats du test (précision, matrice de confusion, historique)
    mlp_eval.json       résultats de --eval-only
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

if __name__ == "__main__":
    print("Chargement de PyTorch…", flush=True)  # peut prendre 10-20 s
warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
import torch  # noqa: E402
from torch import nn  # noqa: E402

from nets import ARCHS, DEFAULT_HIDDEN, DEFAULT_POOL, MLP, build, describe  # noqa: E402,F401  (MLP : compatibilité)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "dataset"
OUT = ROOT / "models"


def load_windows(data_dir: Path, window: int, channels: list[str]):
    """Renvoie {split: [(segment_key, label_nom, features)]}."""
    feat_cols = [f"{c}_{i}" for i in range(window) for c in channels]
    rows = defaultdict(list)
    with open(data_dir / "windows_all.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["split"]].append(((r["session_id"], r["segment_id"]), r["label"], [float(r[c]) for c in feat_cols]))
    return rows


def norm_vectors(mean: dict, std: dict, channels, window):
    m = torch.tensor([mean[c] for c in channels] * window)
    s = torch.tensor([std[c] for c in channels] * window)
    return m, s


def to_tensors(items, label_index, mean, std):
    x = torch.tensor([it[2] for it in items], dtype=torch.float32).reshape(len(items), -1)
    y = torch.tensor([label_index[it[1]] for it in items], dtype=torch.long)
    return (x - mean) / std, y


def accuracy(model, x, y):
    if len(y) == 0:
        return 0.0
    model.eval()
    with torch.no_grad():
        return (model(x).argmax(1) == y).float().mean().item()


def score(model, items, labels, mean, std):
    """Précision, matrice de confusion, détail par classe et par segment (labels par nom)."""
    idx = {l: i for i, l in enumerate(labels)}
    known = [it for it in items if it[1] in idx]
    unknown = Counter(it[1] for it in items if it[1] not in idx)
    n = len(labels)
    conf = [[0] * n for _ in range(n)]
    per_seg = defaultdict(lambda: {"n": 0, "ok": 0, "pred": Counter()})
    if known:
        x, y = to_tensors(known, idx, mean, std)
        model.eval()
        with torch.no_grad():
            pred = model(x).argmax(1).tolist()
        for it, t, p in zip(known, y.tolist(), pred):
            conf[t][p] += 1
            s = per_seg[(it[0][0], it[0][1], it[1])]
            s["n"] += 1
            s["ok"] += int(t == p)
            s["pred"][labels[p]] += 1
    total = sum(map(sum, conf))
    correct = sum(conf[i][i] for i in range(n))
    per_class = {}
    for i, l in enumerate(labels):
        row, col = sum(conf[i]), sum(conf[j][i] for j in range(n))
        per_class[l] = {"n": row, "recall": conf[i][i] / row if row else None, "precision": conf[i][i] / col if col else None}
    segments = [
        {"session_id": k[0], "segment_id": k[1], "label": k[2], "n": v["n"], "accuracy": v["ok"] / v["n"], "predicted": dict(v["pred"].most_common())}
        for k, v in sorted(per_seg.items(), key=lambda kv: (kv[0][0], int(kv[0][1]) if kv[0][1].isdigit() else 0))
    ]
    return {
        "accuracy": correct / total if total else None,
        "n": total,
        "labels": labels,
        "confusion": conf,
        "per_class": per_class,
        "segments": segments,
        "unknown_labels": dict(unknown),
    }


def print_score(res):
    labels, conf = res["labels"], res["confusion"]
    print(f"\nTEST : {res['accuracy']:.1%} de bonnes réponses sur {res['n']} fenêtres (lignes = vrai label, colonnes = prédit)\n")
    w = max(8, max(len(l) for l in labels) + 1)
    print(" " * w + "".join(f"{l[:w-1]:>{w}}" for l in labels) + f"{'rappel':>{w}}")
    for i, l in enumerate(labels):
        rec = res["per_class"][l]["recall"]
        print(f"{l:<{w}}" + "".join(f"{conf[i][j]:>{w}}" for j in range(len(labels))) + (f"{rec:>{w}.0%}" if rec is not None else f"{'–':>{w}}"))
    print(f"{'précision':<{w}}" + "".join((f"{p['precision']:>{w}.0%}" if p["precision"] is not None else f"{'–':>{w}}") for p in res["per_class"].values()))
    if res["unknown_labels"]:
        print(f"\n! Labels inconnus du modèle, ignorés : {res['unknown_labels']}")


LEGACY_HZ = 45.5  # modèles et datasets d'avant le passage du sketch à 300 Hz (fréquence non enregistrée)
RATE_TOLERANCE = 0.25  # écart relatif de fréquence toléré entre un modèle et des données


def dataset_hz(info: dict) -> float:
    """Fréquence moyenne des séances d'un dataset (dataset_info.json)."""
    r = info.get("sample_rate_hz")
    if isinstance(r, dict) and r:
        return sum(r.values()) / len(r)
    return float(r) if r else LEGACY_HZ


def export_weights(model, ck: dict, path: Path):
    """Poids en JSON. MLP : couches W, b (inférence en pur Python, comme sur l'ESP32).
    CNN / GRU : tous les tenseurs du réseau par nom (rechargés avec nets.py)."""
    arch = ck.get("arch", "mlp")
    data = {
        "arch": arch,
        "hidden": ck["hidden"],
        "pool": ck.get("pool", DEFAULT_POOL),
        "labels": ck["labels"],
        "channels": ck["channels"],
        "window": ck["window"],
        "sample_rate_hz": ck.get("sample_rate_hz") or LEGACY_HZ,
        "feature_order": ck["feature_order"],
        "window_norm": ck.get("window_norm"),
        "mean": [ck["mean"][c] for c in ck["channels"]],
        "std": [ck["std"][c] for c in ck["channels"]],
        "created_at": ck["created_at"],
        "sessions": ck["sessions"],
    }
    if arch == "mlp":
        data["activation"] = "relu"
        data["layers"] = [{"W": l.weight.detach().tolist(), "b": l.bias.detach().tolist()} for l in model.net if isinstance(l, nn.Linear)]
    else:
        data["tensors"] = {k: v.detach().tolist() for k, v in model.state_dict().items()}
    path.write_text(json.dumps(data), encoding="utf-8")


def emit(kind: str, obj: dict, enabled: bool):
    """Ligne lue par le dashboard pour suivre l'entraînement en direct."""
    if enabled:
        print(f"@@{kind} " + json.dumps(obj), flush=True)


def eval_only(args):
    ck = torch.load(args.out, weights_only=False)
    info = json.loads((args.data / "dataset_info.json").read_text(encoding="utf-8"))
    if info["window"] != ck["window"]:
        raise SystemExit(f"Fenêtre du dataset ({info['window']}) différente de celle du modèle ({ck['window']}).")
    model_hz, data_hz = ck.get("sample_rate_hz") or LEGACY_HZ, dataset_hz(info)
    if abs(data_hz / model_hz - 1) > RATE_TOLERANCE:
        raise SystemExit(
            f"Ces séances sont à {data_hz:.0f} Hz mais le modèle a été entraîné à {model_hz:.0f} Hz : "
            f"ses fenêtres de {ck['window']} échantillons ne durent pas le même temps. Réentraîne un modèle sur des séances à {data_hz:.0f} Hz."
        )
    model = build(ck.get("arch", "mlp"), len(ck["channels"]), ck["window"], ck["hidden"], len(ck["labels"]), 0.0, ck.get("pool", DEFAULT_POOL))
    model.load_state_dict(ck["state_dict"])
    mean, std = norm_vectors(ck["mean"], ck["std"], ck["channels"], ck["window"])
    rows = load_windows(args.data, ck["window"], ck["channels"])
    items = [it for split in rows.values() for it in split]  # toutes les fenêtres, quel que soit le split
    res = score(model, items, ck["labels"], mean, std)
    sessions = sorted({it[0][0] for it in items})
    if not res["n"]:
        raise SystemExit(
            f"Rien à évaluer : aucune fenêtre de {', '.join(sessions) or 'ces séances'} n'a un label connu du modèle "
            f"({', '.join(ck['labels'])}). Labels trouvés : {', '.join(res['unknown_labels']) or 'aucun'}."
        )
    leak = sorted(set(sessions) & set(ck.get("sessions") or []))
    print(f"Évaluation de {args.out.name} sur {len(sessions)} séance(s) : {', '.join(sessions)}")
    if leak:
        print(f"! Séances déjà utilisées pour entraîner ce modèle : {leak} (résultat trop optimiste)")
    print_score(res)
    report = {"kind": "eval", "created_at": datetime.now().isoformat(timespec="seconds"), "model": str(args.out.name),
              "model_created_at": ck.get("created_at"), "sessions": sessions, "leaked_sessions": leak, **res}
    path = args.out.with_name(args.out.stem + "_eval.json")
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    emit("RESULT", {"report": str(path)}, args.progress_json)


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    info = json.loads((args.data / "dataset_info.json").read_text(encoding="utf-8"))
    labels, channels, window = info["labels"], info["channels"], info["window"]
    label_index = {l: i for i, l in enumerate(labels)}
    n_cls, n_in = len(labels), window * len(channels)
    norm = info["normalization_train"]
    mean, std = norm_vectors(norm["mean"], norm["std"], channels, window)

    rows = load_windows(args.data, window, channels)
    if not rows["train"]:
        raise SystemExit("Aucune fenêtre d'entraînement dans le dataset.")

    # validation : des répétitions entières (--val-ratio par label), prises dans le train
    segs_by_label = defaultdict(set)
    for seg, lab, _ in rows["train"]:
        segs_by_label[lab].add(seg)
    rng = random.Random(args.seed)
    val_segs = set()
    for s in segs_by_label.values():
        if len(s) >= 2:
            val_segs.update(rng.sample(sorted(s), max(1, round(args.val_ratio * len(s)))))
    tr_items = [it for it in rows["train"] if it[0] not in val_segs]
    va_items = [it for it in rows["train"] if it[0] in val_segs]

    x_tr, y_tr = to_tensors(tr_items, label_index, mean, std)
    x_va, y_va = to_tensors(va_items, label_index, mean, std) if va_items else (x_tr[:0], y_tr[:0])
    print(f"Fenêtres : train {len(y_tr)} · validation {len(y_va)} · test {len(rows['test'])}  ·  {n_in} entrées, {n_cls} classes {labels}")

    args.hidden = args.hidden or DEFAULT_HIDDEN[args.arch]
    model = build(args.arch, len(channels), window, args.hidden, n_cls, args.dropout, args.pool)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{describe(args.arch, len(channels), window, args.hidden, n_cls, args.pool)}  ·  {n_params} paramètres ({n_params * 4 / 1024:.0f} Ko en float32)", flush=True)

    # pondération des classes (au cas où elles seraient déséquilibrées)
    counts = torch.bincount(y_tr, minlength=n_cls).float()
    loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (n_cls * counts.clamp(min=1)))
    # AdamW : weight decay découplé du gradient (appliqué directement aux poids, pas ajouté à la loss)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    print(f"Optimiseur : AdamW (lr {args.lr:g}, weight decay {args.weight_decay:g})", flush=True)

    history = []
    best = (-1.0, float("inf"), 0, None)  # (val_acc, val_loss, epoch, state)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(y_tr))
        tot = 0.0
        for i in range(0, len(perm), args.batch):
            idx = perm[i : i + args.batch]
            opt.zero_grad()
            xb = x_tr[idx]
            if args.noise > 0:
                xb = xb + args.noise * torch.randn_like(xb)
            loss = loss_fn(model(xb), y_tr[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            va_loss = loss_fn(model(x_va), y_va).item() if len(y_va) else float("nan")
        va_acc = accuracy(model, x_va, y_va) if len(y_va) else accuracy(model, x_tr, y_tr)
        tr_acc = accuracy(model, x_tr, y_tr)
        h = {"epoch": epoch, "train_loss": tot / len(y_tr), "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc}
        history.append(h)
        emit("PROGRESS", h, args.progress_json)
        if (va_acc, -va_loss) > (best[0], -best[1]) or best[3] is None:
            best = (va_acc, va_loss, epoch, {k: v.clone() for k, v in model.state_dict().items()})
        if epoch == 1 or epoch % 25 == 0:
            print(f"époque {epoch:>4}  loss {h['train_loss']:.3f}  train {tr_acc:.1%}  val {va_acc:.1%} (loss {va_loss:.3f})", flush=True)
        if epoch - best[2] >= args.patience:
            print(f"arrêt : pas de progrès en validation depuis {args.patience} époques")
            break

    model.load_state_dict(best[3])
    print(f"\nMeilleure époque : {best[2]} (validation {best[0]:.1%})")

    res = score(model, rows["test"], labels, mean, std) if rows["test"] else None
    if res:
        print_score(res)

    created = datetime.now().isoformat(timespec="seconds")
    ck = {
        "state_dict": model.state_dict(),
        "labels": labels,
        "channels": channels,
        "window": window,
        "sample_rate_hz": round(dataset_hz(info), 2),
        "arch": args.arch,
        "pool": args.pool,
        "hidden": args.hidden,
        "dropout": args.dropout,
        "mean": norm["mean"],
        "std": norm["std"],
        "feature_order": info["feature_order"],
        "window_norm": info.get("window_norm"),
        "test_accuracy": res["accuracy"] if res else None,
        "best_epoch": best[2],
        "sessions": info.get("sessions"),
        "stride": info.get("stride"),
        "noise": args.noise,
        "created_at": created,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, args.out)
    export_weights(model, ck, args.out.with_name(args.out.stem + "_weights.json"))
    report = {
        "kind": "train",
        "created_at": created,
        "model": args.out.name,
        "arch": args.arch,
        "arch_name": ARCHS[args.arch],
        "description": describe(args.arch, len(channels), window, args.hidden, n_cls, args.pool),
        "n_params": n_params,
        "params": {"optimizer": "AdamW", **{k: getattr(args, k) for k in ("arch", "hidden", "pool", "dropout", "epochs", "patience", "lr", "weight_decay", "batch", "seed", "noise")}},
        "dataset": {**{k: info.get(k) for k in ("sessions", "window", "stride", "trim_seconds", "counts", "labels")},
                    "sample_rate_hz": round(dataset_hz(info), 2)},
        "windows": {"train": len(y_tr), "val": len(y_va), "test": len(rows["test"])},
        "best_epoch": best[2],
        "best_val_acc": best[0],
        "history": history,
        "test": res,
    }
    path = args.out.with_name(args.out.stem + "_report.json")
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nModèle sauvegardé : {args.out}")
    emit("RESULT", {"report": str(path)}, args.progress_json)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=list(ARCHS), default="mlp", help="mlp (défaut), cnn (CNN 1D) ou gru")
    ap.add_argument("--hidden", type=int, nargs="+", help="mlp : couches cachées (64 32) · cnn : filtres (32 64 64) · gru : état caché (64)")
    ap.add_argument("--pool", type=int, default=DEFAULT_POOL, help="gru : moyenne par paquets de N échantillons avant le GRU (défaut 3)")
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--patience", type=int, default=60, help="arrêt si la validation ne progresse plus")
    ap.add_argument("--val-ratio", type=float, default=0.15, help="part des répétitions du train mises en validation (défaut 0.15)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2, help="weight decay d'AdamW (défaut 0.01, celui de PyTorch)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.3, help="bruit gaussien ajouté aux entrées normalisées pendant l'entraînement (augmentation)")
    ap.add_argument("--data", type=Path, default=DATA, help="dossier produit par make_dataset.py")
    ap.add_argument("--out", type=Path, default=OUT / "mlp.pt", help="modèle (écrit à l'entraînement, lu par --eval-only)")
    ap.add_argument("--eval-only", action="store_true", help="évaluer --out sur toutes les fenêtres de --data, sans entraîner")
    ap.add_argument("--progress-json", action="store_true", help="lignes @@PROGRESS/@@RESULT pour le dashboard")
    args = ap.parse_args()
    if args.eval_only:
        eval_only(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
