"""Лёгкий 1D-CNN бейзлайн для окон EMG. Быстрый ориентир для сравнения."""
from __future__ import annotations

import torch
import torch.nn as nn


class CNN1D(nn.Module):
    def __init__(self, n_channels: int, n_classes: int, hidden: int = 64, dropout: float = 0.3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=7, padding=3),
                nn.BatchNorm1d(cout),
                nn.GELU(),
                nn.MaxPool1d(2),
            )

        self.features = nn.Sequential(
            block(n_channels, hidden),
            block(hidden, hidden * 2),
            block(hidden * 2, hidden * 2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)  # global average pooling по времени
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)     # (B, C', T')
        x = self.pool(x)         # (B, C', 1)
        return self.head(x)      # (B, n_classes)
