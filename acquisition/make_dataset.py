"""Transforme les séances brutes (data/raw/session_*.csv) en CSV d'entraînement pour un MLP.

Un MLP prend un vecteur de taille fixe : on découpe donc chaque mouvement en fenêtres
glissantes de `--window` échantillons (6 canaux chacun), aplaties en une ligne.

    uv run python acquisition/make_dataset.py                       # fenêtres de 50 (≈1,1 s), pas de 10
    uv run python acquisition/make_dataset.py --window 75 --stride 15
    uv run python acquisition/make_dataset.py --sessions session_20261209_153000 --exclude cercle

Sorties dans data/dataset/ :
    train.csv, test.csv      label, label_id, puis ax_0, ay_0, az_0, gx_0, gy_0, gz_0, ax_1, ... gz_{W-1}
    windows_all.csv          idem + session_id, segment_id, split (pour analyser)
    dataset_info.json        labels, taille de fenêtre, ordre des features, moyenne/écart-type
                             par canal (calculés sur train) pour normaliser, ici et sur l'ESP32.

Règles pour éviter les fuites train/test :
  * une fenêtre ne chevauche jamais deux mouvements (segments) ni un trou dans le flux série ;
  * les passages où le capteur est figé (I2C perdu : 3+ lignes identiques) sont retirés ;
  * on retire `--trim` secondes au début et à la fin de chaque segment (temps de réaction) ;
  * le découpage train/test se fait par segments entiers (jamais des fenêtres voisines
    qui se recouvrent de part et d'autre). Si un label n'a qu'un segment, on coupe ce
    segment dans le temps (début -> train, fin -> test) sans recouvrement.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "dataset"
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]
DEFAULT_HZ = 48.0


def load_session(csv_path: Path):
    meta_path = csv_path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    segments = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            try:
                vals = [float(r[c]) for c in CHANNELS]
                key = (r["session_id"], int(r["segment_id"]), r["label"])
                segments[key].append((int(r["sample_idx"]), float(r["t"]), vals))
            except (KeyError, ValueError):
                continue  # ligne tronquée (ex. séance coupée brutalement)
    hz = meta.get("measured_hz")
    if not hz:
        # pas de .json : estimation sur les segments eux-mêmes
        spans = [(seg[-1][1] - seg[0][1], len(seg)) for seg in segments.values() if len(seg) > 10]
        if spans:
            hz = sum(k - 1 for _, k in spans) / sum(s for s, _ in spans)
        hz = hz or DEFAULT_HZ
    return segments, float(hz)


FROZEN_MIN = 3  # lignes identiques consécutives à partir desquelles le capteur est considéré figé...
FROZEN_MIN_S = 0.05  # ...et au moins 50 ms (à 300 Hz : 15 lignes ; mesuré immobile : jamais plus de 2)
WINDOW_S = 1.1  # durée par défaut d'une fenêtre (50 échantillons à 45 Hz, 330 à 300 Hz)
STRIDE_S = 0.22  # pas par défaut entre deux fenêtres
RATE_TOLERANCE = 0.25  # écart relatif de fréquence toléré entre séances d'un même dataset


def frozen_mask(samples, hz):
    """Repère le capteur figé (I2C perdu : le sketch renvoie toujours la même ligne).

    Un vrai MPU6050 a du bruit : les 6 canaux identiques pendant 50 ms d'affilée n'arrivent pas.
    """
    min_run = max(FROZEN_MIN, round(FROZEN_MIN_S * hz))
    mask = [False] * len(samples)
    i = 0
    while i < len(samples):
        j = i
        while j + 1 < len(samples) and samples[j + 1][2] == samples[i][2]:
            j += 1
        if j - i + 1 >= min_run:
            for k in range(i, j + 1):
                mask[k] = True
        i = j + 1
    return mask


def contiguous_runs(samples, hz):
    """Découpe un segment en morceaux continus et valides.

    Coupe là où le flux s'est interrompu (trou > 0,25 s) et retire les passages où le
    capteur est figé. Renvoie (morceaux, nb de lignes figées retirées).
    """
    samples.sort(key=lambda s: s[0])
    frozen = frozen_mask(samples, hz)
    runs, cur, prev = [], [], None
    for s, fz in zip(samples, frozen):
        if fz:
            if cur:
                runs.append(cur)
            cur, prev = [], None
            continue
        if prev is not None and s[1] - prev[1] > max(0.25, 3.0 / hz):
            runs.append(cur)
            cur = []
        cur.append(s)
        prev = s
    if cur:
        runs.append(cur)
    return runs, sum(frozen)


def windows_of(run, window, stride):
    out = []
    for start in range(0, len(run) - window + 1, stride):
        w = run[start : start + window]
        out.append({"t_start": w[0][1], "t_end": w[-1][1], "features": [v for s in w for v in s[2]]})
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # console Windows (cp1252)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, help=f"échantillons par fenêtre (défaut : {WINDOW_S} s, soit 50 à 45 Hz et 330 à 300 Hz)")
    ap.add_argument("--stride", type=int, help=f"pas entre deux fenêtres, en échantillons (défaut : {STRIDE_S} s)")
    ap.add_argument("--trim", type=float, default=0.25, help="secondes retirées au début et à la fin de chaque segment (défaut 0,25)")
    ap.add_argument("--test-ratio", type=float, default=0.2, help="part de segments mis en test (défaut 0.2)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sessions", nargs="*", help="séances à utiliser (défaut : toutes)")
    ap.add_argument("--exclude", nargs="*", default=[], help="labels à ignorer")
    ap.add_argument("--raw", type=Path, default=RAW_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    files = sorted(args.raw.glob("session_*.csv"))
    if args.sessions:
        wanted = {s.removesuffix(".csv") for s in args.sessions}
        files = [f for f in files if f.stem in wanted]
    if not files:
        raise SystemExit(f"Aucune séance trouvée dans {args.raw}")

    # séance importée déjà normalisée (ex. données de Romain) : sa normalisation devient celle du dataset,
    # pour que ses valeurs arrivent au réseau exactement telles qu'il les a normalisées
    norm_from, norm_given = None, None
    for f in files:
        mp = f.with_suffix(".json")
        sn = json.loads(mp.read_text(encoding="utf-8")).get("source_normalization") if mp.exists() else None
        if sn and norm_from is None:
            norm_from, norm_given = f.stem, sn

    # 0. toutes les séances doivent avoir la même fréquence (45 Hz et 300 Hz ne se mélangent pas)
    loaded = [(f, *load_session(f)) for f in files]
    rates = {f.stem: round(hz, 2) for f, _, hz in loaded}
    lo, hi = min(rates.values()), max(rates.values())
    if hi / lo - 1 > RATE_TOLERANCE:
        detail = ", ".join(f"{k} : {v:.0f} Hz" for k, v in rates.items())
        raise SystemExit(f"Séances à des fréquences différentes ({detail}). Une fenêtre doit toujours durer le même temps : "
                         "choisis des séances enregistrées avec le même sketch.")
    mean_hz = sum(rates.values()) / len(rates)
    if args.window is None:
        args.window = max(5, round(WINDOW_S * mean_hz))
    if args.stride is None:
        args.stride = max(1, round(STRIDE_S * mean_hz))

    # 1. fenêtres par segment
    seg_windows: dict[tuple, list] = {}
    seg_label: dict[tuple, str] = {}
    dropped_short = Counter()
    gaps = 0
    frozen = {}
    for f, segments, hz in loaded:
        trim = int(round(args.trim * hz))
        for (sid, seg_id, label), samples in segments.items():
            if label in args.exclude or not samples:
                continue
            ws = []
            runs, n_frozen = contiguous_runs(samples, hz)
            if n_frozen:
                frozen[(f.stem, seg_id, label)] = (n_frozen, len(samples))
            else:
                gaps += max(0, len(runs) - 1)
            first_t, last_t = min(s[1] for s in samples), max(s[1] for s in samples)
            for run in runs:
                # temps de réaction retiré seulement aux vrais bords du segment
                a = trim if run[0][1] == first_t else 0
                b = len(run) - (trim if run[-1][1] == last_t else 0)
                ws += windows_of(run[a:b], args.window, args.stride)
            key = (sid, seg_id)
            if ws:
                seg_windows[key] = ws
                seg_label[key] = label
            else:
                dropped_short[label] += 1

    if not seg_windows:
        raise SystemExit("Aucune fenêtre : segments trop courts pour --window (diminue --window ou --trim).")

    labels = sorted(set(seg_label.values()))
    label_id = {l: i for i, l in enumerate(labels)}

    # 2. split train/test par segments entiers
    rng = random.Random(args.seed)
    split_of: dict[tuple, str] = {}
    temporal_labels = []
    by_label = defaultdict(list)
    for key, lab in seg_label.items():
        by_label[lab].append(key)
    rows = []  # (split, session_id, segment_id, label, features)
    for lab, keys in by_label.items():
        keys.sort()
        if len(keys) >= 2 and args.test_ratio > 0:
            rng.shuffle(keys)
            n_test = max(1, round(len(keys) * args.test_ratio))
            for i, k in enumerate(keys):
                split_of[k] = "test" if i < n_test else "train"
            for k in keys:
                rows += [(split_of[k], k[0], k[1], lab, w["features"]) for w in seg_windows[k]]
        else:
            # un seul segment : coupe temporelle, les fenêtres à cheval sur la coupe sont jetées
            temporal_labels.append(lab)
            for k in keys:
                ws = seg_windows[k]
                if args.test_ratio <= 0 or len(ws) < 2:
                    rows += [("train", k[0], k[1], lab, w["features"]) for w in ws]
                    continue
                cut = ws[0]["t_start"] + (ws[-1]["t_end"] - ws[0]["t_start"]) * (1 - args.test_ratio)
                for w in ws:
                    if w["t_end"] <= cut:
                        rows.append(("train", k[0], k[1], lab, w["features"]))
                    elif w["t_start"] >= cut:
                        rows.append(("test", k[0], k[1], lab, w["features"]))

    # 3. normalisation (stats sur train uniquement)
    acc = [[0.0, 0.0, 0] for _ in CHANNELS]
    for split, *_, feats in rows:
        if split != "train":
            continue
        for j, v in enumerate(feats):
            a = acc[j % 6]
            a[0] += v
            a[1] += v * v
            a[2] += 1
    mean = [a[0] / a[2] if a[2] else 0.0 for a in acc]
    std = [math.sqrt(max(a[1] / a[2] - m * m, 1e-12)) if a[2] else 1.0 for a, m in zip(acc, mean)]
    if norm_given:
        mean, std = [float(v) for v in norm_given["mean"]], [float(v) for v in norm_given["std"]]
        print(f"Normalisation reprise de {norm_from} (ses moyennes / écarts-types), appliquée à toutes les séances.")

    # 4. écriture
    args.out.mkdir(parents=True, exist_ok=True)
    feat_cols = [f"{c}_{i}" for i in range(args.window) for c in CHANNELS]
    rng.shuffle(rows)
    # train/test.csv : valeurs brutes (MLP.py normalise au chargement).
    # train_norm/test_norm.csv : mêmes fenêtres déjà normalisées, (x - moyenne) / écart-type par canal,
    # avec les statistiques du train seul (aucune information du test).
    names = [*(s for s in ("train", "test")), *(f"{s}_norm" for s in ("train", "test"))]
    fh = {s: open(args.out / f"{s}.csv", "w", newline="", encoding="utf-8") for s in names}
    wr = {s: csv.writer(h) for s, h in fh.items()}
    for w in wr.values():
        w.writerow(["label", "label_id", *feat_cols])
    with open(args.out / "windows_all.csv", "w", newline="", encoding="utf-8") as fa:
        wa = csv.writer(fa)
        wa.writerow(["split", "session_id", "segment_id", "label", "label_id", *feat_cols])
        for split, sid, seg, lab, feats in rows:
            vals = [f"{v:g}" for v in feats]
            wr[split].writerow([lab, label_id[lab], *vals])
            wr[split + "_norm"].writerow([lab, label_id[lab], *(f"{(v - mean[j % 6]) / std[j % 6]:.5g}" for j, v in enumerate(feats))])
            wa.writerow([split, sid, seg, lab, label_id[lab], *vals])
    for h in fh.values():
        h.close()

    counts = {s: Counter(r[3] for r in rows if r[0] == s) for s in ("train", "test")}
    info = {
        "labels": labels,
        "label_to_id": label_id,
        "channels": CHANNELS,
        "units": {"ax": "g", "ay": "g", "az": "g", "gx": "deg/s", "gy": "deg/s", "gz": "deg/s"},
        "window": args.window,
        "stride": args.stride,
        "trim_seconds": args.trim,
        "n_features": args.window * len(CHANNELS),
        "feature_order": "temps d'abord : ax_0, ay_0, az_0, gx_0, gy_0, gz_0, ax_1, ...",
        "sample_rate_hz": rates,
        "window_seconds_approx": round(args.window / (sum(rates.values()) / len(rates)), 2),
        "normalization_train": {"mean": dict(zip(CHANNELS, mean)), "std": dict(zip(CHANNELS, std))},
        "counts": {s: dict(sorted(c.items())) for s, c in counts.items()},
        "segments_per_label": {l: len(k) for l, k in sorted(by_label.items())},
        "temporal_split_labels": temporal_labels,
        "normalization_source": norm_from or "train",
        "sessions": [f.stem for f in files],
        "seed": args.seed,
        "frozen_rows_removed": {f"{s} seg {g} ({l})": n for (s, g, l), (n, _) in sorted(frozen.items())},
    }
    (args.out / "dataset_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. résumé
    print(f"Séances : {len(files)}  ·  fréquence mesurée : {', '.join(f'{v} Hz' for v in rates.values())}")
    print(f"Fenêtre : {args.window} échantillons (≈ {info['window_seconds_approx']} s), pas {args.stride}  ->  {info['n_features']} entrées pour le MLP")
    print(f"\n{'label':<20}{'id':>4}{'segments':>10}{'train':>8}{'test':>8}")
    for l in labels:
        print(f"{l:<20}{label_id[l]:>4}{len(by_label[l]):>10}{counts['train'][l]:>8}{counts['test'][l]:>8}")
    print(f"{'total':<20}{'':>4}{len(seg_label):>10}{sum(counts['train'].values()):>8}{sum(counts['test'].values()):>8}")
    if temporal_labels:
        print(f"\n! Un seul segment pour {temporal_labels} : coupe temporelle. Fais plusieurs répétitions pour un test plus fiable.")
    if gaps:
        print(f"! {gaps} interruption(s) du flux série (> 0,25 s) : les fenêtres ne les traversent pas.")
    if frozen:
        print("! Capteur figé (I2C perdu, vérifie les fils SDA/SCL) : lignes retirées")
        for (sess, seg_id, lab), (n, tot) in sorted(frozen.items()):
            print(f"    {sess} segment {seg_id} ({lab}) : {n}/{tot}")
    if dropped_short:
        print(f"! Segments trop courts pour une fenêtre, ignorés : {dict(dropped_short)}")
    tr = counts["train"]
    if tr and max(tr.values()) > 2 * max(1, min(tr.values())):
        print("! Classes déséquilibrées (x2 ou plus) : pense à pondérer la loss ou à réenregistrer.")
    print(f"\nÉcrit dans {args.out}: train.csv, test.csv, train_norm.csv, test_norm.csv (normalisés), windows_all.csv, dataset_info.json")


if __name__ == "__main__":
    main()
