"""Normalise des séances (z-score par canal) et écrit des copies normalisées.

    uv run python acquisition/normalize_sessions.py --sessions session_20261211_120052 session_romain

Moyenne / écart-type utilisés :
  * ceux d'une séance importée déjà normalisée (ex. session_romain, champ "source_normalization")
    si elle fait partie des séances choisies : tout passe dans son espace ;
  * sinon, calculés sur toutes les lignes des séances choisies.

Sortie (le dossier est vidé à chaque fois : un seul jeu de moyennes / écarts-types à la fois) :
  data/normalized/<session>.csv                        mêmes colonnes que data/raw, valeurs normalisées
  data/normalized/classes/<classe>/<session>_segNNN.csv  une répétition par fichier, comme data/classes
  data/normalized/normalization.json                   moyennes, écarts-types, séances
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "normalized")
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="classes à laisser de côté")
    args = ap.parse_args()

    files = []
    for sid in args.sessions:
        f = args.raw / f"{sid.removesuffix('.csv')}.csv"
        if not f.exists():
            raise SystemExit(f"Séance introuvable : {f.name}")
        files.append(f)
    exclude = set(args.exclude)

    # 1. moyennes / écarts-types
    source, mean, std = None, None, None
    for f in files:
        mp = f.with_suffix(".json")
        sn = json.loads(mp.read_text(encoding="utf-8")).get("source_normalization") if mp.exists() else None
        if sn:
            source, mean, std = f.stem, [float(v) for v in sn["mean"]], [float(v) for v in sn["std"]]
            break
    if mean is None:
        acc = [[0.0, 0.0, 0] for _ in CHANNELS]
        for f in files:
            with open(f, newline="", encoding="utf-8") as fh:
                for r in csv.DictReader(fh):
                    if r["label"] in exclude:
                        continue
                    for k, c in enumerate(CHANNELS):
                        v = float(r[c])
                        acc[k][0] += v
                        acc[k][1] += v * v
                        acc[k][2] += 1
        if not acc[0][2]:
            raise SystemExit("Aucune ligne à normaliser.")
        mean = [a[0] / a[2] for a in acc]
        std = [math.sqrt(max(a[1] / a[2] - m * m, 1e-12)) for a, m in zip(acc, mean)]
        source = "séances choisies"
    print(f"Normalisation : {source}")
    for c, m, s in zip(CHANNELS, mean, std):
        print(f"  {c} : moyenne {m:9.4f}   écart-type {s:9.4f}")

    # 2. écriture
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "classes").mkdir(parents=True)
    per_label = Counter()
    for n, f in enumerate(files, 1):
        segs = defaultdict(list)
        with open(f, newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            cols = rd.fieldnames
            with open(args.out / f.name, "w", newline="", encoding="utf-8") as fo:
                w = csv.writer(fo)
                w.writerow(cols)
                for r in rd:
                    if r["label"] in exclude:
                        continue
                    for k, c in enumerate(CHANNELS):
                        r[c] = f"{(float(r[c]) - mean[k]) / std[k]:.6g}"
                    row = [r[c] for c in cols]
                    w.writerow(row)
                    segs[(r["label"], int(r["segment_id"]))].append(row)
        for (label, seg), rows in segs.items():
            d = args.out / "classes" / label
            d.mkdir(exist_ok=True)
            with open(d / f"{f.stem}_seg{seg:03d}.csv", "w", newline="", encoding="utf-8") as fo:
                w = csv.writer(fo)
                w.writerow(cols)
                w.writerows(rows)
            per_label[label] += 1
        print(f"@@PROGRESS {json.dumps({'step': n, 'total': len(files), 'session': f.stem})}")
        print(f"{f.stem} : {len(segs)} répétitions normalisées")

    (args.out / "normalization.json").write_text(json.dumps({
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "sessions": [f.stem for f in files],
        "excluded_labels": sorted(exclude),
        "mean": dict(zip(CHANNELS, mean)),
        "std": dict(zip(CHANNELS, std)),
        "repetitions_per_label": dict(sorted(per_label.items())),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nÉcrit dans {args.out} : {len(files)} séance(s), {sum(per_label.values())} répétitions "
          f"{dict(sorted(per_label.items()))}")


if __name__ == "__main__":
    main()
