"""Честная оценка по сессиям: LOSO (матрица ошибок, точность по каждой сессии)
и кривая обучения (точность vs число обучающих сессий)."""
from __future__ import annotations

import glob
import json
import os
import re
from typing import Dict, List, Optional

import numpy as np
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from config import Config
from utils.dataset import build_dataset, EMGWindowDataset
from utils.train import (seed_everything, train_model, evaluate, compute_class_weights,
                         pick_device)
from utils.metrics import confusion
from models import CNNTransformer

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_sessions(raw_dir: str, manifest_dir: Optional[str] = None, cfg: Optional[Config] = None):
    """Собрать датасеты по манифестам сессий (data/manifest_auto_s*.csv)."""
    import pandas as pd
    manifest_dir = manifest_dir or os.path.join(_ROOT, "data")
    cfg = cfg or Config()
    cfg.task = "movement_side"
    csvs = sorted(glob.glob(os.path.join(manifest_dir, "manifest_auto_*.csv")))
    # общий список классов по всем манифестам (иначе индексы сессий разъедутся)
    labs = set()
    for csv in csvs:
        m = pd.read_csv(csv)
        labs |= set((m["movement"].astype(str) + "_" + m["side"].astype(str)).tolist())
    labels = sorted(labs)
    DS = {}
    for csv in csvs:
        key = re.search(r"manifest_auto_(.+)\.csv", os.path.basename(csv)).group(1)
        DS[key] = build_dataset(csv, raw_dir, cfg, label_names=labels)
    return DS, cfg


def _fit_eval(DS, train_s: List[int], test_s: int, cfg: Config, dev):
    seed_everything(42)
    names = DS[train_s[0]].label_names
    X = np.concatenate([DS[s].X for s in train_s]); y = np.concatenate([DS[s].y for s in train_s])
    it, iv = train_test_split(np.arange(len(y)), test_size=0.15, stratify=y, random_state=42)
    m = CNNTransformer(cfg.n_channels, len(names), cfg)
    res = train_model(m, EMGWindowDataset(X[it], y[it]), EMGWindowDataset(X[iv], y[iv]),
                      cfg, class_weights=compute_class_weights(y, len(names)), verbose=False)
    met, yt, yp = evaluate(res["model"], DataLoader(EMGWindowDataset(DS[test_s].X, DS[test_s].y),
                           batch_size=cfg.batch_size), dev)
    return met, yt, yp


import torch
from sklearn.metrics import f1_score


@torch.no_grad()
def movement_only(model, ds: EMGWindowDataset, names, rest_name: str = "rest", device="cpu"):
    """Оценка ТОЛЬКО различения движений (rest исключён из двусмысленности).

    Как определяется movement-only:
      1) из теста берём окна, чья ИСТИННАЯ метка — движение (не rest);
      2) предсказание = argmax по классам движений (rest выкинут из выбора вообще);
    Так метрика отвечает: «когда движение реально есть — угадано ли КАКОЕ», без влияния
    порога тишины/rest. Возврат: (метрики, y_true, y_pred).
    """
    rest_idx = names.index(rest_name) if rest_name in names else -1
    loader = DataLoader(ds, batch_size=64)
    ys, ps = [], []
    for xb, fb, yb in loader:
        logits = model(xb.to(device), fb.to(device) if fb.numel() else None).clone()
        if rest_idx >= 0:
            logits[:, rest_idx] = -1e9        # rest не может быть предсказанием
        ps.append(logits.argmax(1).cpu().numpy())
        ys.append(yb.numpy())
    yt = np.concatenate(ys); yp = np.concatenate(ps)
    keep = yt != rest_idx                     # только истинные движения
    yt, yp = yt[keep], yp[keep]
    if len(yt) == 0:
        return {"accuracy": 0.0, "f1_macro": 0.0}, yt, yp
    acc = float((yt == yp).mean())
    f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    return {"accuracy": acc, "f1_macro": f1}, yt, yp


def loso(DS, cfg: Config, epochs: int = 50):
    """Leave-one-session-out. Возврат: точность по каждой сессии, суммарная матрица, классы."""
    cfg.max_epochs = epochs
    dev = pick_device(cfg.device)
    names = DS[list(DS)[0]].label_names
    nc = len(names)
    per_session = {}
    CM = np.zeros((nc, nc), dtype=int)
    for test_s in sorted(DS):
        train_s = [s for s in DS if s != test_s]
        met, yt, yp = _fit_eval(DS, train_s, test_s, cfg, dev)
        per_session[test_s] = met
        CM += confusion(yt, yp, nc)
    return per_session, CM, names


def compute_report(DS, cfg: Config, epochs: int = 40, with_loso: bool = True):
    """Посчитать отчёт: кривая по сессиям (+ LOSO по каждой + матрица ошибок). Небыстро."""
    names = DS[sorted(DS)[0]].label_names
    report = {"names": list(names), "sessions": [str(s) for s in sorted(DS)],
              "learning_curve": {str(k): v for k, v in learning_curve(DS, cfg, epochs=epochs).items()}}
    if with_loso:
        per_session, CM, _ = loso(DS, cfg, epochs=epochs)
        report["loso"] = {str(s): {"accuracy": m["accuracy"], "f1_macro": m["f1_macro"]}
                          for s, m in per_session.items()}
        report["confusion"] = CM.tolist()
    return report


def save_report(report: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


def load_report(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def learning_curve(DS, cfg: Config, test_sessions: Optional[List[int]] = None, epochs: int = 40,
                   ks: Optional[List[int]] = None):
    """Точность на отложенной сессии в зависимости от числа обучающих сессий.

    test_sessions — на каких сессиях мерить (по умолч. последние 2, чтобы не считать долго).
    ks — какие размеры обучения брать (по умолч. все 1..S-1; можно подмножество для скорости).
    Возврат: {n_train: средняя_точность}.
    """
    cfg.max_epochs = epochs
    dev = pick_device(cfg.device)
    all_s = sorted(DS)
    if test_sessions is None:
        test_sessions = all_s[-2:]
    if ks is None:
        ks = list(range(1, len(all_s)))
    curve = {}
    for k in ks:
        if k < 1 or k >= len(all_s):
            continue
        accs = []
        for test_s in test_sessions:
            others = [s for s in all_s if s != test_s]
            train_s = others[:k]
            met, _, _ = _fit_eval(DS, train_s, test_s, cfg, dev)
            accs.append(met["accuracy"])
        curve[k] = float(np.mean(accs))
    return curve
