"""Гибридная модель CNN-Transformer для окон EMG (+гиро).

Вход:  (B, C, T)   — C каналов, T отсчётов
Выход: (B, n_classes) логиты

Идея (как в курсовой): многомасштабные свёртки ловят локальные паттерны
активации, свёртка по каналам сжимает время, а Transformer-энкодер связывает
разнесённые во времени фрагменты движения.
"""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn

from config import Config


class MultiScaleConv(nn.Module):
    """Параллельные Conv1d с разными ядрами -> конкатенация по каналам."""

    def __init__(self, in_ch: int, hidden: int, kernels: List[int]):
        super().__init__()
        self.branches = nn.ModuleList()
        for k in kernels:
            self.branches.append(nn.Sequential(
                nn.Conv1d(in_ch, hidden, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(hidden),
                nn.GELU(),
            ))
        self.out_ch = hidden * len(kernels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([b(x) for b in self.branches], dim=1)


class PositionalEncoding(nn.Module):
    """Синусоидальное позиционное кодирование, добавляется к (B, T, d)."""

    def __init__(self, d_model: int, max_len: int = 4096):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class CNNTransformer(nn.Module):
    def _in_norm(self, x):
        """Per-window instance-норма (каждое окно само-нормируется) — уменьшает разрыв
        распределений между сеансами (domain shift). Считается ПО ГРУППАМ каналов, чтобы
        не смешивать масштабы EMG-полосы / низких частот / акселерометра."""
        n = self.cfg_n_emg
        groups = [(0, n), (n, 2 * n), (2 * n, x.shape[1])]  # EMG-полоса, низкие, акс
        outs = []
        for a, b in groups:
            if b <= a:
                continue
            g = x[:, a:b]
            mu = g.mean(dim=(1, 2), keepdim=True)
            sd = g.std(dim=(1, 2), keepdim=True) + 1e-5     # общий масштаб группы (сохраняет соотношение каналов)
            outs.append((g - mu) / sd)
        return torch.cat(outs, dim=1)

    def __init__(self, n_channels: int, n_classes: int, cfg: Config):
        super().__init__()
        self.cfg_n_emg = cfg.n_emg
        self.use_in_norm = bool(getattr(cfg, "in_norm", False))
        self.stem = MultiScaleConv(n_channels, cfg.cnn_hidden, cfg.cnn_kernels)

        # свёртка по каналам с уменьшением временного разрешения
        self.channel_conv = nn.Sequential(
            nn.Conv1d(self.stem.out_ch, cfg.d_model,
                      kernel_size=cfg.downsample * 2 + 1,
                      stride=cfg.downsample,
                      padding=cfg.downsample),
            nn.BatchNorm1d(cfg.d_model),
            nn.GELU(),
        )

        self.pos = PositionalEncoding(cfg.d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model, nhead=cfg.n_heads,
            dim_feedforward=cfg.ff_dim, dropout=cfg.dropout,
            batch_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)

        # ветка инженерных признаков окна (Hudgins + акс), если заданы
        self.n_feat = int(getattr(cfg, "n_feat", 0) or 0)
        head_in = cfg.d_model
        if self.n_feat > 0:
            self.feat_proj = nn.Sequential(
                nn.LayerNorm(self.n_feat), nn.Linear(self.n_feat, cfg.d_model // 2), nn.GELU())
            head_in += cfg.d_model // 2

        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Dropout(cfg.dropout),
            nn.Linear(head_in, n_classes),
        )

    def forward(self, x: torch.Tensor, feat: torch.Tensor = None) -> torch.Tensor:
        # x: (B, C, T); feat: (B, n_feat) или None
        if self.use_in_norm:
            x = self._in_norm(x)      # само-нормировка окна (устойчивость к смене сеанса)
        x = self.stem(x)              # (B, hidden*len(k), T)
        x = self.channel_conv(x)      # (B, d_model, T')
        x = x.transpose(1, 2)         # (B, T', d_model)
        x = self.pos(x)
        x = self.transformer(x)       # (B, T', d_model)
        x = x.mean(dim=1)             # усреднение по времени -> (B, d_model)
        if self.n_feat > 0 and feat is not None:
            x = torch.cat([x, self.feat_proj(feat)], dim=1)
        return self.head(x)           # (B, n_classes)
