"""Importe un dataset IMU au format JSON « imu-axis-zscore-300hz-v1 » (ex. les données de Romain)
comme une séance du projet, utilisable dans le dashboard à côté des tiennes.

    uv run python acquisition/import_json.py chemin/dataset-imu-normalise.json --name romain
    uv run python acquisition/import_json.py chemin/dataset.json.zip --name romain   (le .zip marche aussi)

Ce que fait l'import :
  * prend le champ `windows` : des fenêtres de 2 s à 300 Hz (600 lignes), comme tes répétitions.
    Chaque fenêtre devient une répétition (segment). Exemples réels et synthétiques ensemble ;
  * les valeurs du fichier sont déjà normalisées (z-scores avec SA moyenne / SON écart-type,
    axis_mean / axis_std). Elles sont écrites en g et °/s dans data/raw/session_<nom>.csv pour
    vivre avec tes séances, et sa normalisation est gardée dans le .json ("source_normalization").
    make_dataset.py la reprend telle quelle pour tout le dataset : ses valeurs arrivent au
    réseau exactement comme il les a normalisées, et les tiennes passent dans le même espace ;
  * range aussi chaque répétition dans data/classes/<classe>/.
Les noms de classe sont simplifiés comme les tiens (Éclair -> eclair, Cercle -> cercle).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import unicodedata
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
FORMAT = "imu-axis-zscore-300hz-v1"


def clean_label(name: str) -> str:
    """Même règle que le dashboard : ASCII minuscule, espaces -> _."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().strip().lower()
    return re.sub(r"[^a-z0-9_]", "", re.sub(r"[\s\-]+", "_", name))


def read_source(path: Path) -> dict:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".json") and not n.startswith("__MACOSX")]
            if len(names) != 1:
                raise SystemExit(f"Le zip doit contenir un seul fichier .json (trouvé : {names})")
            with z.open(names[0]) as f:
                return json.load(io.TextIOWrapper(f, encoding="utf-8"))
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="fichier .json (ou .zip qui le contient)")
    ap.add_argument("--name", required=True, help="nom court de la personne / source (ex. romain)")
    ap.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--classes", type=Path, default=ROOT / "data" / "classes")
    ap.add_argument("--force", action="store_true", help="remplacer un import déjà fait sous ce nom")
    args = ap.parse_args()

    name = clean_label(args.name)
    if not name:
        raise SystemExit("--name invalide")
    d = read_source(args.source)
    if d.get("format") != FORMAT:
        raise SystemExit(f"Format inattendu : {d.get('format')!r} (attendu {FORMAT!r})")
    mean, std = [float(v) for v in d["axis_mean"]], [float(v) for v in d["axis_std"]]
    if len(mean) != 6 or len(std) != 6:
        raise SystemExit("axis_mean / axis_std doivent avoir 6 valeurs (ax..gz)")
    hz = round(1000.0 / d.get("step_ms", 1000 / 300), 2)

    items = []  # (label, [(t_ms, valeurs en g / °/s)], origin, capturedAt)
    for cls in d["classes"]:
        label = clean_label(cls["name"])
        for smp in cls["samples"]:
            for win in smp.get("windows") or []:
                if len(win) >= 10:
                    rows = [(r[0], [r[k + 1] * std[k] + mean[k] for k in range(6)]) for r in win]
                    items.append((label, rows, smp.get("origin") or "?", smp.get("capturedAt")))
    if not items:
        raise SystemExit("Aucune fenêtre trouvée dans le fichier.")

    sid = f"session_{name}"
    args.raw.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = args.raw / f"{sid}.csv", args.raw / f"{sid}.json"
    if csv_path.exists() and not args.force:
        raise SystemExit(f"{csv_path.name} existe déjà : relance avec --force pour le remplacer.")
    for old in args.classes.glob(f"*/{sid}_seg*.csv"):  # ancien import du même nom
        old.unlink()

    segments, rows_per_label, origins = [], Counter(), Counter()
    t_offset = 0.0
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["session_id", "segment_id", "label", "sample_idx", "t", *CHANNELS])
        for seg_id, (label, rows, origin, _) in enumerate(items):
            t0 = rows[0][0]
            for i, (t_ms, vals) in enumerate(rows):
                # 7 chiffres significatifs : on retrouve ses z-scores à ~1e-6 près
                w.writerow([sid, seg_id, label, i, f"{t_offset + (t_ms - t0) / 1000:.4f}", *(f"{v:.7g}" for v in vals)])
            t_offset += (rows[-1][0] - t0) / 1000 + 1.0  # 1 s entre deux répétitions : pas de fenêtre à cheval
            segments.append({"segment_id": seg_id, "label": label, "rows": len(rows), "origin": origin})
            rows_per_label[label] += len(rows)
            origins[origin] += 1

    dates = sorted(x[3] for x in items if x[3])
    meta = {
        "session_id": sid,
        "mode": "import",
        "source": f"{args.source.name} ({name})",
        "format": FORMAT,
        "origins": dict(origins),
        "started_at": dates[0][:19] if dates else datetime.now().isoformat(timespec="seconds"),
        "imported_at": datetime.now().isoformat(timespec="seconds"),
        "status": "importee",
        "rows": sum(rows_per_label.values()),
        "rows_per_label": dict(rows_per_label),
        "measured_hz": hz,
        "recorded_seconds": round(sum(rows_per_label.values()) / hz, 1),
        "segments": segments,
        "channels": CHANNELS,
        "units": {"ax": "g", "ay": "g", "az": "g", "gx": "deg/s", "gy": "deg/s", "gz": "deg/s"},
        # sa normalisation, reprise telle quelle par make_dataset.py pour tout le dataset
        "source_normalization": {"mean": mean, "std": std},
    }
    json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from class_files import export_session  # noqa: E402

    n = export_session(csv_path, args.classes)
    reps = Counter(s["label"] for s in segments)
    print(f"{sid} : {len(segments)} répétitions à {hz:g} Hz ({dict(origins)}) -> {dict(sorted(reps.items()))}")
    print(f"{n} fichiers dans {args.classes}")


if __name__ == "__main__":
    main()
