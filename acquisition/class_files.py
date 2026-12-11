"""Un CSV par enregistrement (répétition d'un mouvement), rangé dans le dossier de sa classe.

    data/classes/<classe>/<session_id>_seg<NNN>.csv

Mêmes colonnes que data/raw/session_*.csv. Le dashboard écrit ces fichiers pendant
l'enregistrement. Ce script range aussi les séances déjà enregistrées :

    uv run python acquisition/class_files.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
HEADER = ["session_id", "segment_id", "label", "sample_idx", "t", *CHANNELS]
ROOT = Path(__file__).resolve().parent.parent


def class_csv_path(classes_dir: Path, label: str, session_id: str, segment_id: int) -> Path:
    return classes_dir / label / f"{session_id}_seg{int(segment_id):03d}.csv"


def export_session(session_csv: Path, classes_dir: Path) -> int:
    """Découpe une séance en un CSV par segment. Ne réécrit pas les fichiers déjà là. Renvoie le nb de fichiers écrits."""
    groups: dict[tuple, list] = {}
    with open(session_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                key = (r["session_id"], int(r["segment_id"]), r["label"])
            except (KeyError, ValueError):
                continue  # ligne tronquée
            if not key[2]:
                continue
            groups.setdefault(key, []).append([r.get(c, "") for c in HEADER])
    written = 0
    for (sid, seg, label), rows in groups.items():
        path = class_csv_path(classes_dir, label, sid, seg)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(HEADER)
            w.writerows(rows)
        written += 1
    return written


def export_all(raw_dir: Path, classes_dir: Path) -> int:
    return sum(export_session(p, classes_dir) for p in sorted(raw_dir.glob("session_*.csv")))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "classes")
    args = ap.parse_args()
    n = export_all(args.raw, args.out)
    print(f"{n} fichier(s) écrit(s) dans {args.out}")
    for d in sorted(p for p in args.out.glob("*") if p.is_dir()):
        print(f"  {d.name:<12} {len(list(d.glob('*.csv')))} enregistrement(s)")


if __name__ == "__main__":
    main()
