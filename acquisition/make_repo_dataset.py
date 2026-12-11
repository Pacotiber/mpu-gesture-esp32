"""Dataset commun aux 7 personnes du dépôt Dataset_mpu_movement (data/Dataset_mpu_movement).

Les personnes n'ont pas toutes le même format : certaines sont en g et °/s à 300 Hz, d'autres à
100 Hz et déjà normalisées fichier par fichier (sans unité). Le seul format commun est donc :

    100 Hz, 200 échantillons (2 s) par répétition, z-score par axe calculé sur la répétition elle-même.

Un z-score par fichier efface toute normalisation affine faite avant (par personne ou par fichier),
d'où le même résultat pour tout le monde. En direct, le dashboard refait la même chose sur chaque
fenêtre : moyenne de 3 échantillons à 300 Hz -> 100 Hz, puis z-score de la fenêtre.

Une répétition = une fenêtre. Le split train / test se fait par groupe : une répétition synthétique
reste du même côté que la répétition réelle dont elle dérive (Mahel, Oscar).

Usage :
    python acquisition/make_repo_dataset.py
    python acquisition/make_repo_dataset.py --repo data/Dataset_mpu_movement --out data/dataset --test-ratio 0.2
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
WINDOW = 200
HZ = 100
EPS = 1e-6
SKIP = ("correspondance", "metadata", "normalization", "sensor_outlier")


def read_rows(path: Path) -> list[list[float]]:
    """Les 6 dernières colonnes de chaque ligne (ax..gz chez tout le monde)."""
    with path.open(encoding="utf-8", newline="") as f:
        r = csv.reader(f)
        next(r)
        return [[float(x) for x in row[-6:]] for row in r if row]


def downsample3(rows):
    return [[sum(rows[i + k][c] for k in range(3)) / 3 for c in range(6)] for i in range(0, len(rows) - 2, 3)]


def fit(rows, n=WINDOW):
    """Recadre au centre si trop long, répète le dernier échantillon si trop court."""
    if len(rows) > n:
        s = (len(rows) - n) // 2
        return rows[s : s + n]
    return rows + [rows[-1]] * (n - len(rows))


def zscore(rows):
    """z-score par axe sur la répétition ; un axe constant devient 0."""
    n = len(rows)
    out = [[0.0] * 6 for _ in rows]
    for c in range(6):
        col = [r[c] for r in rows]
        m = sum(col) / n
        sd = (sum((v - m) ** 2 for v in col) / n) ** 0.5
        for i, v in enumerate(col):
            out[i][c] = (v - m) / sd if sd > EPS else 0.0
    return out


def files(base: Path, pattern: str):
    return [f for f in sorted(base.glob(pattern)) if not f.name.startswith(SKIP)]


def load(repo: Path):
    """[(personne, label, groupe, chemin, transformation)]"""
    items = []

    def add(person, base, pattern, label_of, group_of=lambda f: f.name, kind="100"):
        for f in files(repo / base, pattern):
            items.append((person, label_of(f), group_of(f), f, kind))

    by_dir = lambda f: f.parent.name
    add("paco", "paco/100hz/classes", "*/*.csv", by_dir)
    add("romain", "romain/100hz/classes", "*/*.csv", by_dir)
    add("aude", "aude/classes", "*/*.csv", by_dir, kind="aude300")
    add("maxime", "maxime", "*/*.csv", by_dir)
    add("jolann", "jolann", "*.csv", lambda f: f.stem.split("_")[1])

    # Oscar : une synthétique est groupée avec la répétition brute dont elle dérive (colonne source)
    src = {}
    corr = repo / "oscar/classes/correspondance.csv"
    if corr.exists():
        src = {r["fichier"]: r["source"] for r in csv.DictReader(corr.open(encoding="utf-8"))}
    add("oscar", "oscar/classes", "*/*.csv", by_dir, lambda f: src.get(f"{f.parent.name}/{f.name}", f.name))

    # Mahel : idem avec parent_file de metadata.csv
    parent = {}
    meta = repo / "mahel/metadata.csv"
    if meta.exists():
        parent = {r["file"]: (r["parent_file"] or r["file"]) for r in csv.DictReader(meta.open(encoding="utf-8"))}
    add("mahel", "mahel", "*/*.csv", by_dir, lambda f: parent.get(f"{f.parent.name}/{f.name}", f.name))
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=ROOT / "data" / "Dataset_mpu_movement")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "dataset")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exclude", nargs="*", default=[], help="labels à ignorer")
    ap.add_argument("--persons", nargs="*", default=[], help="seulement ces personnes (défaut : toutes)")
    args = ap.parse_args()

    if not args.repo.exists():
        raise SystemExit(f"Dépôt introuvable : {args.repo} (clone-le ou fais un git pull).")
    items = [it for it in load(args.repo) if it[1] not in args.exclude and (not args.persons or it[0] in args.persons)]
    if not items:
        raise SystemExit("Aucune répétition trouvée.")
    labels = sorted({it[1] for it in items})
    print(f"{len(items)} répétitions, {len(labels)} classes : {', '.join(labels)}")
    for person, n in Counter(it[0] for it in items).items():
        print(f"  {person:7s} {n:5d}  ({', '.join(f'{l} {c}' for l, c in sorted(Counter(i[1] for i in items if i[0] == person).items()))})")

    # split par groupe, label par label
    rng = random.Random(args.seed)
    groups = defaultdict(set)
    for person, label, group, _, _ in items:
        groups[label].add((person, group))
    test_groups = set()
    for label, gs in groups.items():
        gs = sorted(gs)
        rng.shuffle(gs)
        test_groups.update(gs[: round(args.test_ratio * len(gs))])

    args.out.mkdir(parents=True, exist_ok=True)
    feat = [f"{c}_{i}" for i in range(WINDOW) for c in CHANNELS]
    head = ["split", "session_id", "segment_id", "label", "label_id"] + feat
    counts = {"train": Counter(), "test": Counter()}
    by_person = {"train": Counter(), "test": Counter()}
    clipped = 0
    out_all = (args.out / "windows_all.csv").open("w", encoding="utf-8", newline="")
    outs = {s: (args.out / f"{s}.csv").open("w", encoding="utf-8", newline="") for s in ("train", "test")}
    w_all = csv.writer(out_all)
    w_split = {s: csv.writer(f) for s, f in outs.items()}
    w_all.writerow(head)
    for w in w_split.values():
        w.writerow(head[1:])
    for k, (person, label, group, path, kind) in enumerate(items):
        rows = read_rows(path)
        if kind == "aude300":
            # capteur d'Aude à ±4 g / ±500 °/s : écrêté aux plages des autres (±2 g / ±250 °/s), puis 100 Hz
            lim = [2, 2, 2, 250, 250, 250]
            for r in rows:
                for c in range(6):
                    if abs(r[c]) > lim[c]:
                        r[c] = max(-lim[c], min(lim[c], r[c]))
                        clipped += 1
            rows = downsample3(rows)
        x = zscore(fit(rows))
        split = "test" if (person, group) in test_groups else "train"
        seg = f"{person}:{group}"
        vals = [f"{v:.5g}" for r in x for v in r]
        row = [split, f"repo_{person}", seg, label, labels.index(label)] + vals
        w_all.writerow(row)
        w_split[split].writerow(row[1:])
        counts[split][label] += 1
        by_person[split][person] += 1
        if k and k % 1000 == 0:
            print(f"  {k} / {len(items)} répétitions", flush=True)
    out_all.close()
    for f in outs.values():
        f.close()
    # ces fenêtres sont déjà normalisées : *_norm.csv = mêmes fichiers
    for s in ("train", "test"):
        (args.out / f"{s}_norm.csv").write_bytes((args.out / f"{s}.csv").read_bytes())

    info = {
        "labels": labels,
        "label_to_id": {l: i for i, l in enumerate(labels)},
        "channels": CHANNELS,
        "units": {c: "z-score" for c in CHANNELS},
        "window": WINDOW,
        "stride": None,
        "trim_seconds": 0,
        "n_features": WINDOW * len(CHANNELS),
        "feature_order": "temps d'abord : ax_0, ay_0, az_0, gx_0, gy_0, gz_0, ax_1, ...",
        "sample_rate_hz": HZ,
        "window_seconds_approx": WINDOW / HZ,
        "window_norm": "zscore",
        "normalization_train": {"mean": {c: 0.0 for c in CHANNELS}, "std": {c: 1.0 for c in CHANNELS}},
        "normalization_source": "z-score par répétition (chaque fenêtre est normalisée sur elle-même)",
        "counts": {s: dict(sorted(c.items())) for s, c in counts.items()},
        "segments_per_label": dict(sorted(Counter(it[1] for it in items).items())),
        "per_person": {s: dict(sorted(c.items())) for s, c in by_person.items()},
        "temporal_split_labels": [],
        "sessions": sorted({f"repo_{it[0]}" for it in items}),
        "source": "Dataset_mpu_movement (dépôt GitHub)",
        "seed": args.seed,
        "frozen_rows_removed": {},
    }
    (args.out / "dataset_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\ntrain {sum(counts['train'].values())} · test {sum(counts['test'].values())} fenêtres de {WINDOW} × 6 (100 Hz, 2 s)")
    if clipped:
        print(f"Aude : {clipped} valeurs écrêtées à ±2 g / ±250 °/s")
    print(f"Écrit dans {args.out}")


if __name__ == "__main__":
    main()
