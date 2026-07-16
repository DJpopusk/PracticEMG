"""Плеер EMG-каналов (осциллограф): 8 каналов бегут во времени.

Запуск из папки проекта:
    python scripts/emg_player.py ~/Downloads/бицепс.txt --replay     # проиграть запись
    python scripts/emg_player.py ~/Downloads/live.txt                # вживую (растущий файл)
    python scripts/emg_player.py --udp                               # вживую по UDP (порт 6321)

Опции: --window <сек в кадре>, --gain <усиление>, --accel (добавить 3 оси акселерометра).
Каналы подписаны emg1..8 в порядке КОЛОНОК txt (может не совпадать с номерами в мониторе).

ВАЖНО (--udp): на порту 6321 может слушать только ОДИН процесс. Либо плеер, либо
`unity_stream --udp` — не оба сразу.
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from collections import deque

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from utils.realtime import parse_line, follow_txt, follow_udp


def _reader(path, replay, emg_buf, gy_buf, t_buf, lock, n_emg=8, n_gyro=3, udp_port=None):
    """Фоновый поток: читает источник и кладёт отсчёты в буферы (replay — в реальном темпе)."""
    def source():
        if udp_port is not None:
            for ln in follow_udp(udp_port):
                yield ln
        elif replay:
            for ln in open(path, encoding="utf-8", errors="ignore").read().splitlines()[1:]:
                yield ln
        else:
            for ln in follow_txt(path):
                yield ln

    last_t = None
    for ln in source():
        p = parse_line(ln, n_emg, n_gyro)
        if p is None:
            continue
        t, emg, gyro = p
        if replay and t is not None and last_t is not None:
            dt = t - last_t
            if 0 < dt < 0.5:
                time.sleep(dt)
        if t is not None:
            last_t = t
        with lock:
            emg_buf.append(emg)
            gy_buf.append(gyro)
            t_buf.append(t if t is not None else (t_buf[-1] + 0.003 if t_buf else 0.0))


def play(path, replay=True, window_sec=6.0, gain=1.0, show_accel=False, fps=30, udp_port=None):
    n_emg, n_gyro, fs = 8, 3, 300
    N = int(window_sec * fs)
    emg_buf, gy_buf, t_buf = deque(maxlen=N), deque(maxlen=N), deque(maxlen=N)
    lock = threading.Lock()
    threading.Thread(target=_reader,
                     args=(path, replay, emg_buf, gy_buf, t_buf, lock, n_emg, n_gyro, udp_port),
                     daemon=True).start()
    src_name = f"UDP:{udp_port}" if udp_port is not None else os.path.basename(path)

    n_rows = n_emg + (n_gyro if show_accel else 0)
    labels = [f"emg{c+1}" for c in range(n_emg)] + (["accX", "accY", "accZ"] if show_accel else [])
    colors = plt.cm.tab10(np.linspace(0, 1, 10))

    # каждый канал — в своей рамке (subplot), общая ось времени
    fig, axes = plt.subplots(n_rows, 1, sharex=True, figsize=(11, 0.85 * n_rows + 1.2))
    if n_rows == 1:
        axes = [axes]
    lines = []
    for i, ax in enumerate(axes):
        (ln,) = ax.plot([], [], lw=0.9, color=colors[i % 10])
        lines.append(ln)
        ax.set_ylabel(labels[i], rotation=0, ha="right", va="center", fontsize=9)
        ax.set_yticks([])
        ax.grid(alpha=0.15, axis="x")
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
    mode = "REPLAY" if (replay and udp_port is None) else "LIVE"
    axes[0].set_title(f"EMG player — {src_name}  [{mode}]")
    axes[-1].set_xlabel("время, с")

    rng = [None] * n_rows        # сглаженный y-диапазон каждого канала (без дёрганья рамки)

    def update(_):
        with lock:
            if len(emg_buf) < 5:
                return lines
            E = np.asarray(emg_buf, dtype=float)
            G = np.asarray(gy_buf, dtype=float)
            T = np.asarray(t_buf, dtype=float)
        T = T - T[0]
        data = [E[:, c] for c in range(n_emg)]
        if show_accel:
            data += [G[:, j] for j in range(n_gyro)]
        for i, (ax, ln, y) in enumerate(zip(axes, lines, data)):
            ln.set_data(T, y)
            # авто-калибровка Y под амплитуду ИМЕННО этого канала (робастно, со сглаживанием)
            lo, hi = np.percentile(y, [2, 98])
            c = (lo + hi) / 2.0
            half = max((hi - lo) / 2.0, 1e-6) / max(gain, 1e-3)
            target = (c - half * 1.25, c + half * 1.25)
            rng[i] = target if rng[i] is None else (0.8 * rng[i][0] + 0.2 * target[0],
                                                    0.8 * rng[i][1] + 0.2 * target[1])
            ax.set_ylim(rng[i])
        axes[-1].set_xlim(max(0.0, T[-1] - window_sec), T[-1] + 0.1)
        return lines

    # ВАЖНО: держим ссылку на анимацию, иначе её удалит сборщик мусора и окно будет пустым
    ani = FuncAnimation(fig, update, interval=1000 / fps, blit=False, cache_frame_data=False)
    fig._emg_ani = ani  # ещё одна ссылка на всякий случай
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", help="txt-файл (не нужен при --udp)")
    ap.add_argument("--replay", action="store_true", help="проиграть готовую запись")
    ap.add_argument("--udp", nargs="?", type=int, const=6321, default=None,
                    help="читать поток прибора по UDP (порт, по умолч. 6321)")
    ap.add_argument("--window", type=float, default=6.0, help="секунд в кадре")
    ap.add_argument("--gain", type=float, default=1.0, help="усиление по вертикали")
    ap.add_argument("--accel", action="store_true", help="показать 3 оси акселерометра")
    a = ap.parse_args()
    if a.udp is None and not a.path:
        ap.error("укажи txt-файл или --udp")
    play(os.path.expanduser(a.path) if a.path else None, replay=a.replay, window_sec=a.window,
         gain=a.gain, show_accel=a.accel, udp_port=a.udp)
