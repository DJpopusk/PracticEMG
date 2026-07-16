"""Стриминг распознавания в Unity по UDP (localhost).

Python читает растущий txt, классифицирует жест и вынимает вектор гравитации из
акселерометра (столбцы, которые прибор пишет как gyrox/y/z = внутренний акс),
и шлёт JSON-пакет в Unity. Unity крутит руку по гравитации и показывает жест.

Пакет:
    {"label":"curl","conf":0.87,"off":false,"grav":[x,y,z],"probs":{...}}
"""
from __future__ import annotations

import json
import socket
import time
from collections import Counter, deque
from typing import Optional

import numpy as np

from utils.checkpoint import load_checkpoint
from utils.realtime import RealtimeClassifier, follow_txt, follow_udp, parse_line
from utils.detector import ShirtOffDetector


# per-канальные опорные уровни RMS (покой -> 0/синий, актив -> 1/красный)
EMG_REST = np.array([763.2, 410.3, 252.9, 233.2, 386.2, 64.9, 74.8, 256.0])
EMG_ACTIVE = np.array([1242.6, 1288.6, 1202.1, 702.8, 907.3, 172.7, 951.9, 809.2])
_EMG_DENOM = np.maximum(EMG_ACTIVE - EMG_REST, 1.0)


def _intensity(clf: RealtimeClassifier) -> list:
    """Нормированная интенсивность по 8 EMG-каналам (0..1) из буфера."""
    e = np.asarray(clf.emg, dtype=float)
    if len(e) == 0:
        return [0.0] * 8
    rms = np.sqrt(((e - e.mean(0)) ** 2).mean(0))
    inten = np.clip((rms - EMG_REST) / _EMG_DENOM, 0.0, 1.0)
    return [round(float(x), 3) for x in inten]


def _gravity(clf: RealtimeClassifier, tail: int = 80) -> list:
    """Нормированный вектор акселерометра по ПОСЛЕДНИМ ~0.3с (не по всему буферу —
    иначе повтор сглаживается и прогресс не доходит до 0)."""
    g = np.asarray(clf.gyro, dtype=float)
    if len(g) == 0:
        return [0.0, -1.0, 0.0]
    v = g[-tail:].mean(axis=0)
    n = np.linalg.norm(v)
    if n < 1e-6:
        return [0.0, -1.0, 0.0]
    v = v / n
    return [float(v[0]), float(v[1]), float(v[2])]


class ProgressTracker:
    """Прогресс движения p in [0,1]: 0 в покое/низу, ~1 на пике, падает на возврате.

    curl (локоть, акс на корпусе не видит) -> ведёт огибающая EMG;
    lateral/press -> ведёт отклонение ориентации акса от позы покоя.
    Оба сигнала нормируются на бегущий максимум (с медленным спадом), берём максимум —
    поэтому на возврате p снижается, и рука робота возвращается.
    """

    def __init__(self, decay: float = 0.99, hold_decay: float = 0.82):
        self.rest_grav = None
        self.decay = decay
        self.hold_decay = hold_decay   # удержание пика прогресса (рука доводит подъём и плавно спадает)
        self._hold = 0.0
        # бегущие min/max огибающих ОТДЕЛЬНО НА КАЖДОЕ ДВИЖЕНИЕ (иначе громкий curl/lateral
        # завышает общий max и у более тихого press p не дотягивает до 1 — рука не доходит).
        self.bands = {}                # movement -> [emax, emin]

    def _band(self, cur, mx, mn):
        """Асимметричная огибающая: быстро к экстремуму, медленно обратно."""
        mx = cur if cur > mx else mx * self.decay + cur * (1 - self.decay)
        mn = cur if cur < mn else mn * self.decay + cur * (1 - self.decay)
        return mx, mn

    def update(self, label: str, grav: list, emg_env: float) -> float:
        g = np.asarray(grav, dtype=float)
        if label == "rest":
            self.rest_grav = g if self.rest_grav is None else 0.9 * self.rest_grav + 0.1 * g
            self._hold = 0.0
            return 0.0
        if self.rest_grav is None:
            self.rest_grav = g
        # прогресс ведёт огибающая EMG, нормированная по СВОЕМУ движению: у каждого класса
        # свой диапазон (emax/emin), поэтому press доходит до 1 независимо от громкости curl.
        mv = label.split("_")[0]                       # curl/lateral/press (без стороны)
        b = self.bands.setdefault(mv, [1e-6, 0.0])
        b[0], b[1] = self._band(emg_env, b[0], b[1])
        p = (emg_env - b[1]) / (b[0] - b[1] + 1e-9)
        p = float(np.clip(p, 0.0, 1.0))
        # удержание пика: p идёт вверх мгновенно, вниз — плавно (рука доводит подъём)
        self._hold = max(p, self._hold * self.hold_decay)
        out = self._hold
        if out < 0.12:      # почти расслаблен -> рука полностью вниз
            out = 0.0
        return round(out, 3)


class LabelSmoother:
    """Стабильная метка = большинство из последних n предсказаний (убирает мигание)."""

    def __init__(self, n: int = 5):
        self.buf = deque(maxlen=n)

    def update(self, label: str) -> str:
        self.buf.append(label)
        return Counter(self.buf).most_common(1)[0][0]


def _send_loop(source_lines, clf, sock, addr, cfg, realtime_delay=None):
    step_native, since = None, 0
    last_t = None
    tracker = ProgressTracker()
    smoother = LabelSmoother(n=5)
    prev_label = None
    for line in source_lines:
        p = parse_line(line, cfg.n_emg, cfg.n_gyro)
        if p is None:
            continue
        # для replay: выдерживаем реальный темп по timestamp
        if realtime_delay is not None and p[0] is not None:
            if last_t is not None:
                dt = p[0] - last_t
                if 0 < dt < 1:
                    time.sleep(dt)
            last_t = p[0]
        clf.push(*p)
        since += 1
        if step_native is None and clf._span_sec() > 0.2:
            fs = len([x for x in clf.t if x is not None]) / max(clf._span_sec(), 1e-6)
            step_native = max(1, int(cfg.step_sec * fs))
        if step_native and since >= step_native:
            since = 0
            res = clf.predict()
            if res is None:
                continue
            label, conf, off, allp = res
            grav = _gravity(clf)
            inten = _intensity(clf)
            e = np.asarray(clf.emg, dtype=float)[-80:]  # последние ~0.3с
            emg_env = float(np.abs(e - e.mean(0)).mean(0).max()) if len(e) else 0.0  # огибающая самого активного канала
            prog = tracker.update(label, grav, emg_env)   # прогресс движения (для возврата руки)
            slabel = smoother.update(label)               # сглаженная метка
            lat = clf.latency_ms()   # clock-free отставание (не зависит от синхронности часов)
            msg = {"label": slabel, "conf": round(conf, 3), "off": off,
                   "grav": grav, "inten": inten, "prog": prog, "lat": lat,
                   "probs": {k: round(v, 3) for k, v in allp.items()}}
            sock.sendto(json.dumps(msg).encode("utf-8"), addr)
            if slabel != prev_label:                       # видно, что робот получает
                print(f"  -> {slabel} ({conf:.2f})", flush=True)
                prev_label = slabel


def _make_clf(checkpoint, device):
    model, cfg, names = load_checkpoint(checkpoint, device=device)
    # три уровня по движению акселерометра: снято(<18) < покой(<70) < движение
    clf = RealtimeClassifier(model, cfg, names, device=device,
                             off_detector=ShirtOffDetector(threshold=18.0),
                             move_threshold=70.0,
                             emg_move_factor=2.0,   # во сколько раз громче базы покоя = «движение»
                             rest_hold=2,           # тихих окон подряд до перехода в rest
                             unknown_thr=0.5)       # уверенность < 0.5 -> "move?" (неизвестное движение)
    return clf, cfg


def run_unity_stream(txt_path: str, checkpoint: str = "data/models/cnn_transformer.pt",
                     host: str = "127.0.0.1", port: int = 5005,
                     device: str = "cpu", poll: float = 0.15):
    """Живой режим: следим за файлом прибора и шлём в Unity."""
    clf, cfg = _make_clf(checkpoint, device)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"стримлю в Unity -> {host}:{port}  (источник: {txt_path})")
    _send_loop(follow_txt(txt_path, poll=poll), clf, sock, (host, port), cfg)


def run_unity_stream_udp(udp_port: int = 6321, checkpoint: str = "data/models/cnn_transformer.pt",
                         host: str = "127.0.0.1", port: int = 5005, device: str = "cpu"):
    """Живой режим по UDP: слушаем поток прибора (напр. с Windows-отправителя) и шлём в Unity."""
    clf, cfg = _make_clf(checkpoint, device)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"приём UDP :{udp_port} -> Unity {host}:{port}")
    _send_loop(follow_udp(udp_port), clf, sock, (host, port), cfg)


def replay_to_unity(recorded_file: str, checkpoint: str = "data/models/cnn_transformer.pt",
                    host: str = "127.0.0.1", port: int = 5005, device: str = "cpu"):
    """Тест без прибора: проигрываем готовую запись в реальном темпе."""
    clf, cfg = _make_clf(checkpoint, device)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    lines = open(recorded_file, encoding="utf-8", errors="ignore").read().splitlines()[1:]
    print(f"replay {recorded_file} -> Unity {host}:{port}")
    _send_loop(iter(lines), clf, sock, (host, port), cfg, realtime_delay=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("source", nargs="?", help="путь к txt (живой) или записи (--replay)")
    ap.add_argument("--replay", action="store_true", help="проиграть готовую запись")
    ap.add_argument("--udp", type=int, nargs="?", const=6321, default=None,
                    help="слушать UDP-порт прибора вместо файла (по умолчанию 6321)")
    ap.add_argument("--checkpoint", default="data/models/cnn_transformer.pt")
    ap.add_argument("--port", type=int, default=5005, help="порт Unity")
    args = ap.parse_args()
    if args.udp is not None:
        run_unity_stream_udp(args.udp, checkpoint=args.checkpoint, port=args.port)
    elif args.replay:
        replay_to_unity(args.source, checkpoint=args.checkpoint, port=args.port)
    else:
        run_unity_stream(args.source, checkpoint=args.checkpoint, port=args.port)
