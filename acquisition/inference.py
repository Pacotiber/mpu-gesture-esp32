"""Inférence à partir de models/mlp_weights.json.

MLP : en pur Python, sans PyTorch. C'est exactement le calcul à reproduire sur l'ESP32 :
    x = fenêtre aplatie (ax_0, ay_0, az_0, gx_0, gy_0, gz_0, ax_1, ...)
    x = (x - mean[canal]) / std[canal]
    pour chaque couche : x = W x + b, puis ReLU sauf après la dernière
    probabilités = softmax(x)

CNN 1D / GRU : même normalisation, puis le réseau de nets.py rechargé avec PyTorch
(le premier chargement de PyTorch prend 10 à 20 s).
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def zscore_window(samples, nc):
    """z-score par axe calculé sur la fenêtre ; un axe constant devient 0 (comme make_repo_dataset.py)."""
    n = len(samples)
    out = [list(s[:nc]) for s in samples]
    for c in range(nc):
        m = sum(s[c] for s in out) / n
        sd = (sum((s[c] - m) ** 2 for s in out) / n) ** 0.5
        for s in out:
            s[c] = (s[c] - m) / sd if sd > 1e-6 else 0.0
    return out


def decimation(hz: float | None, model_hz: float, tol: float) -> int | None:
    """Facteur entier k tel que hz / k ≈ fréquence du modèle (1 si déjà bonne), None sinon."""
    if not hz:
        return 1
    k = max(1, round(hz / model_hz))
    return k if abs(hz / (k * model_hz) - 1) <= tol else None


class Model:
    def __init__(self, path: Path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.arch: str = d.get("arch", "mlp")
        self.labels: list[str] = d["labels"]
        self.channels: list[str] = d["channels"]
        self.window: int = d["window"]
        self.sample_rate_hz: float = d.get("sample_rate_hz") or 45.5  # 45.5 : modèles d'avant le sketch à 300 Hz
        self.mean: list[float] = d["mean"]
        self.std: list[float] = d["std"]
        # "zscore" : chaque fenêtre est normalisée sur elle-même, axe par axe (dataset du dépôt, 100 Hz)
        self.window_norm: str | None = d.get("window_norm")
        self.created_at = d.get("created_at")
        self.sessions = d.get("sessions") or []
        self.layers = []
        self._net = None
        if self.arch == "mlp":
            self.layers = [(l["W"], l["b"]) for l in d["layers"]]
        else:
            warnings.filterwarnings("ignore", message="Failed to initialize NumPy")
            import torch

            if str(ROOT) not in sys.path:
                sys.path.insert(0, str(ROOT))
            from nets import DEFAULT_POOL, build

            self._torch = torch
            self._net = build(self.arch, len(self.channels), self.window, d.get("hidden"), len(self.labels), 0.0, d.get("pool", DEFAULT_POOL))
            self._net.load_state_dict({k: torch.tensor(v) for k, v in d["tensors"].items()})
            self._net.eval()

    @staticmethod
    def needs_torch(path: Path) -> bool:
        """Vrai si le modèle n'est pas un MLP (chargement lent : à faire hors du fil des requêtes)."""
        with open(path, encoding="utf-8") as f:
            head = f.read(200)
        return '"arch"' in head and '"arch": "mlp"' not in head

    def predict(self, samples: list[list[float]]) -> list[float]:
        """samples : `window` échantillons de 6 valeurs (ax..gz), du plus ancien au plus récent."""
        if len(samples) != self.window:
            raise ValueError(f"il faut {self.window} échantillons, reçu {len(samples)}")
        nc = len(self.channels)
        if self.window_norm == "zscore":
            samples = zscore_window(samples, nc)
        x = [(v - self.mean[k]) / self.std[k] for s in samples for k, v in enumerate(s[:nc])]
        if self._net is not None:
            t = self._torch
            with t.no_grad():
                x = self._net(t.tensor([x], dtype=t.float32))[0].tolist()
        else:
            last = len(self.layers) - 1
            for i, (W, b) in enumerate(self.layers):
                x = [sum(w * xi for w, xi in zip(row, x)) + bi for row, bi in zip(W, b)]
                if i < last:
                    x = [v if v > 0 else 0.0 for v in x]
        m = max(x)
        e = [math.exp(v - m) for v in x]
        s = sum(e)
        return [v / s for v in e]
