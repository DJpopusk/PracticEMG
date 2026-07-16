"""Прогон записи через модель -> таймлайн распознавания (для визуализации).

Использует ту же логику, что и реалтайм (скользящее окно + motion-gate покоя),
поэтому картинка соответствует тому, что увидит робот.
"""
from __future__ import annotations

import os

import numpy as np

from utils.checkpoint import load_checkpoint
from utils.realtime import RealtimeClassifier, parse_line
from utils.detector import ShirtOffDetector

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def predict_timeline(path: str, checkpoint: str = None,
                     device: str = "cpu") -> dict:
    """Прогнать txt-запись. Возврат: сырые каналы + метки распознавания по времени."""
    checkpoint = checkpoint or os.path.join(_ROOT, "data", "models", "cnn_transformer.pt")
    model, cfg, names = load_checkpoint(checkpoint, device=device)
    clf = RealtimeClassifier(model, cfg, names, device=device, off_detector=ShirtOffDetector())

    lines = open(path, encoding="utf-8", errors="ignore").read().splitlines()[1:]
    emg, t_raw = [], []
    pred_t, labels, confs, offs = [], [], [], []
    since, step_native = 0, None

    for line in lines:
        p = parse_line(line, cfg.n_emg, cfg.n_gyro)
        if p is None:
            continue
        t, e, g = p
        clf.push(t, e, g)
        emg.append(e); t_raw.append(t)
        since += 1
        if step_native is None and clf._span_sec() > 0.2:
            fs = len([x for x in clf.t if x is not None]) / max(clf._span_sec(), 1e-6)
            step_native = max(1, int(cfg.step_sec * fs))
        if step_native and since >= step_native:
            since = 0
            res = clf.predict()
            if res is not None:
                pred_t.append(t); labels.append(res[0]); confs.append(res[1]); offs.append(res[2])

    emg = np.asarray(emg, dtype=float)
    t_raw = np.asarray([x if x is not None else np.nan for x in t_raw], dtype=float)
    base = np.nanmin(t_raw)
    t_raw = t_raw - base
    pred_t = np.asarray([(x - base) for x in pred_t], dtype=float)
    return {
        "emg": emg,                      # (N, 8) сырые каналы
        "t": t_raw,                      # (N,) время, с от начала
        "pred_t": pred_t,                # (M,) центры окон предсказания
        "labels": labels,                # (M,) метки
        "confs": np.asarray(confs),      # (M,) уверенность
        "offs": offs,                    # (M,) майка снята
        "names": names,
        "n_emg": cfg.n_emg,
        "step_sec": cfg.step_sec,
    }
