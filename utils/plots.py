"""Графики для ноутбуков: сигналы, история обучения, матрица ошибок."""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt

from utils.metrics import confusion


def plot_channels(sig: np.ndarray, fs: int, n_emg: int = 8, title: str = ""):
    """sig: (T, C). Рисуем EMG-каналы (и гиро, если есть) со сдвигом по вертикали."""
    T, C = sig.shape
    t = np.arange(T) / fs
    fig, ax = plt.subplots(figsize=(12, 6))
    offset = 0.0
    for c in range(C):
        ch = sig[:, c]
        span = (ch.max() - ch.min()) or 1.0
        ax.plot(t, ch / span + offset, lw=0.7)
        name = f"emg{c+1}" if c < n_emg else f"gyro{c-n_emg+1}"
        ax.text(-0.01 * t[-1], offset, name, ha="right", va="center", fontsize=8)
        offset += 1.3
    ax.set_xlabel("время, с")
    ax.set_yticks([])
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_history(history: List[Dict]):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history])
    ax[0].set_title("train loss"); ax[0].set_xlabel("эпоха")
    ax[1].plot(ep, [h["accuracy"] for h in history], label="val acc")
    ax[1].plot(ep, [h["f1_macro"] for h in history], label="val f1")
    ax[1].set_title("валидация"); ax[1].set_xlabel("эпоха"); ax[1].legend()
    fig.tight_layout()
    return fig


def plot_confusion(y_true: np.ndarray, y_pred: np.ndarray, label_names: List[str]):
    cm = confusion(y_true, y_pred, len(label_names))
    fig, ax = plt.subplots(figsize=(1.2 * len(label_names) + 2, 1.2 * len(label_names) + 1))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(label_names))); ax.set_xticklabels(label_names, rotation=45, ha="right")
    ax.set_yticks(range(len(label_names))); ax.set_yticklabels(label_names)
    ax.set_xlabel("предсказано"); ax.set_ylabel("истинно")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig
