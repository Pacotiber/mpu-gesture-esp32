"""Les architectures entraînables : MLP, CNN 1D et GRU.

Toutes reçoivent la même entrée que le MLP : une fenêtre normalisée et aplatie
(batch, window * canaux), dans l'ordre temporel ax_0, ay_0, az_0, gx_0, gy_0, gz_0, ax_1, ...
Le CNN et le GRU la remettent en forme (temps × canaux) eux-mêmes.

`hidden` change de sens selon l'architecture :
    mlp : taille de chaque couche cachée          (défaut 64 32)
    cnn : nombre de filtres de chaque convolution  (défaut 32 64 64)
    gru : taille de l'état caché, répétée pour empiler des couches (défaut 64 ; 64 64 = 2 couches)
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

ARCHS = {"mlp": "MLP", "cnn": "CNN 1D", "gru": "GRU"}
DEFAULT_HIDDEN = {"mlp": [64, 32], "cnn": [32, 64, 64], "gru": [64]}
DEFAULT_POOL = 3  # GRU : moyenne par paquets de 3 échantillons (300 Hz -> 100 pas/s), 3x plus rapide


class MLP(nn.Module):
    def __init__(self, n_in: int, hidden: list[int], n_out: int, dropout: float):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)  # nom gardé : les anciens mlp.pt se rechargent tels quels

    def forward(self, x):
        return self.net(x)


class CNN1D(nn.Module):
    """Convolutions dans le temps (noyau 7 puis 5), max-pooling entre elles, moyenne globale, puis classifieur."""

    def __init__(self, n_ch: int, window: int, filters: list[int], n_out: int, dropout: float):
        super().__init__()
        self.n_ch, self.window = n_ch, window
        layers, d = [], n_ch
        for i, f in enumerate(filters):
            k = 7 if i == 0 else 5
            layers += [nn.Conv1d(d, f, k, padding=k // 2), nn.ReLU()]
            if i < len(filters) - 1:
                layers.append(nn.MaxPool1d(2))
            d = f
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, n_out))

    def forward(self, x):
        x = x.view(x.shape[0], self.window, self.n_ch).transpose(1, 2)  # (batch, canaux, temps)
        return self.head(self.features(x).mean(dim=2))


class GRUNet(nn.Module):
    """GRU sur la fenêtre (sous-échantillonnée par moyenne), classifieur sur le dernier état caché."""

    def __init__(self, n_ch: int, window: int, hidden: list[int], n_out: int, dropout: float, pool: int = DEFAULT_POOL):
        super().__init__()
        self.n_ch, self.window, self.pool = n_ch, window, max(1, pool)
        layers = len(hidden)
        self.gru = nn.GRU(n_ch, hidden[0], num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden[0], n_out))

    def forward(self, x):
        x = x.view(x.shape[0], self.window, self.n_ch)
        if self.pool > 1:
            x = F.avg_pool1d(x.transpose(1, 2), self.pool, self.pool).transpose(1, 2)
        _, h = self.gru(x)
        return self.head(h[-1])


def build(arch: str, n_ch: int, window: int, hidden: list[int] | None, n_out: int, dropout: float, pool: int = DEFAULT_POOL) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"architecture inconnue : {arch} (choix : {', '.join(ARCHS)})")
    hidden = list(hidden or DEFAULT_HIDDEN[arch])
    if arch == "mlp":
        return MLP(n_ch * window, hidden, n_out, dropout)
    if arch == "cnn":
        return CNN1D(n_ch, window, hidden, n_out, dropout)
    return GRUNet(n_ch, window, hidden, n_out, dropout, pool)


def describe(arch: str, n_ch: int, window: int, hidden: list[int], n_out: int, pool: int = DEFAULT_POOL) -> str:
    if arch == "mlp":
        return f"MLP {n_ch * window} -> {' -> '.join(map(str, hidden))} -> {n_out}"
    if arch == "cnn":
        return f"CNN 1D {n_ch} canaux × {window} pas, filtres {' -> '.join(map(str, hidden))}, moyenne globale -> {n_out}"
    steps = window // max(1, pool)
    return f"GRU {n_ch} canaux × {steps} pas (moyenne par {pool}), état {hidden[0]} × {len(hidden)} couche(s) -> {n_out}"
