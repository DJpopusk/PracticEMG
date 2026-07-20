"""Сборка датасета окон из сырых записей по manifest.csv и Dataset для PyTorch.

manifest.csv (одна строка = один файл записи):
    file,subject,movement,side
    20260702_092026965.txt,s01,curl,left
    ...
Метки движения/стороны берутся из manifest; окна одной записи наследуют её метку.
Колонка subject нужна для честной кросс-валидации (leave-subject-out).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import Config
from utils.io import parse_txt, trim_recording, Recording
from utils.preprocess import (process_recording, make_windows, bandpass, notch,
                              active_mask, count_mask, calibrate_threshold,
                              window_active_fraction, resample_to, window_features)

# распайка (0-индекс каналов): пары «одна мышца», нечёт=правая/чёт=левая
_MUSCLE_PAIRS = {"pec": (0, 1), "delt": (2, 3), "bic": (4, 5), "lat": (6, 7)}
# какая мышца ДОЛЖНА доминировать для движения (грудную не берём — шумит)
_EXPECTED_MUSCLE = {"curl": "bic", "lateral": "delt", "press": "delt"}


@dataclass
class WindowedDataset:
    X: np.ndarray            # (N, C, T) float32 — готово для Conv1d
    y: np.ndarray            # (N,) int64
    groups: np.ndarray       # (N,) subject id (для GroupKFold / LOSO)
    label_names: List[str]   # индекс класса -> имя
    F: np.ndarray = None     # (N, n_feat) инженерные признаки окна (опц.)


def _target_column(row: pd.Series, task: str) -> str:
    mv = str(row["movement"])
    if mv == "rest":              # покой — единый класс, без стороны
        return "rest"
    if task == "side":
        return str(row["side"])
    if task == "movement":
        return mv
    if task == "movement_side":
        return f"{mv}_{row['side']}"
    raise ValueError(f"Неизвестная задача: {task}")


def _filtered_emg(rec: Recording, cfg: Config) -> np.ndarray:
    """EMG после bandpass+notch (без ресемпла/zscore) — для детекции активности."""
    emg = bandpass(rec.emg, rec.fs, cfg.band_low, cfg.band_high, cfg.filter_order)
    return notch(emg, rec.fs, cfg.notch_freq, cfg.notch_q)


def _pinout_keep(rec: Recording, cfg: Config, movement: str, n_win: int) -> np.ndarray:
    """Маска окон (n_win,): True, если для данного движения доминирует ОЖИДАЕМАЯ мышца
    (по распайке). Окна, где горит не та мышца (кривой повтор/артефакт/сползла майка),
    получают False — чистим выбросы. Энергия по СЫРОЙ амплитуде (до нормировки)."""
    expname = _EXPECTED_MUSCLE.get(movement)
    if expname is None:
        return np.ones(n_win, dtype=bool)
    ef = resample_to(np.abs(_filtered_emg(rec, cfg)[:, :cfg.n_emg]), rec.fs, cfg.fs_target)
    aw = make_windows(ef, cfg.window_len, cfg.step_len)      # (n, win, 8)
    if aw.shape[0] == 0:
        return np.ones(n_win, dtype=bool)
    e = aw.mean(axis=1)                                       # (n, 8) сред. |амплитуда|
    # активация ОТНОСИТЕЛЬНО базового уровня канала (дельта абсолютно громче из-за
    # посадки, но по отн. активации curl->бицепс, lateral->дельта — см. диагностику)
    base = np.median(e, axis=0, keepdims=True) + 1e-8
    rel = e / base
    pair = {name: rel[:, a] + rel[:, b] for name, (a, b) in _MUSCLE_PAIRS.items()}
    exp = pair[expname]
    others = np.maximum.reduce([v for k, v in pair.items()   # без грудной (шумит)
                                if k != expname and k != "pec"])
    keep = exp >= others
    out = np.ones(n_win, dtype=bool)
    m = min(len(keep), n_win)
    out[:m] = keep[:m]
    return out


def _calibrate_from_rest(man: pd.DataFrame, raw_dir: str, cfg: Config,
                         rest_label: str, k: float) -> float | None:
    """Порог активности по всем записям покоя (movement == rest_label). None, если их нет."""
    rest_files = man[man["movement"] == rest_label]["file"].tolist()
    thrs = []
    for f in rest_files:
        rec = parse_txt(os.path.join(raw_dir, str(f)), n_emg=cfg.n_emg, n_gyro=cfg.n_gyro)
        rec = trim_recording(rec, cfg.trim_sec)
        thrs.append(calibrate_threshold(_filtered_emg(rec, cfg)[:, :cfg.n_emg], int(rec.fs), k=k))
    return float(np.mean(thrs)) if thrs else None


def build_dataset(
    manifest_path: str,
    raw_dir: str,
    cfg: Config,
    active_only: bool = False,
    exclude_labels: tuple = (),
    rest_label: str = "rest",
    active_frac: float = 0.5,
    calib_k: float = 3.0,
    label_names: list = None,
    rest_from_quiet: bool = False,
    active_calib: str = "rest",   # "rest" = порог из rest-файлов; "file" = по каждому файлу
    rep_counts: dict | None = None,  # {имя_файла: число_повторов} — точная разметка по счёту
    clean_pinout: bool = False,   # выкидывать окна движений, где доминирует не та мышца
) -> WindowedDataset:
    """Прочитать manifest, обработать каждый файл и нарезать на окна.

    active_only=True: для файлов-движений оставляем только активные окна
        (порог калибруется по записям покоя `rest_label`); окна покоя берём как есть.
    exclude_labels: метки задачи, которые не попадают в датасет (например ('noise',)).
    label_names: зафиксировать глобальный список классов (важно, когда сессии в разных
        манифестах — иначе индексы классов разъезжаются между сессиями).
    """
    man = pd.read_csv(manifest_path)
    required = {"file", "subject", "movement", "side"}
    missing = required - set(man.columns)
    if missing:
        raise ValueError(f"В manifest не хватает колонок: {missing}")

    # порог активности движений: "rest" — абсолютный из rest-файлов; "file"/нет покоя —
    # относительный по каждому файлу (active_mask сам, thr=None). Второй устойчивее.
    thr = None
    if active_only and active_calib == "rest":
        thr = _calibrate_from_rest(man, raw_dir, cfg, rest_label, calib_k)

    if label_names is not None:
        labels = list(label_names)   # глобальный список классов (одинаков для всех сессий)
    else:
        labels = sorted({_target_column(r, cfg.task) for _, r in man.iterrows()
                         if _target_column(r, cfg.task) not in exclude_labels})
    label_to_idx = {name: i for i, name in enumerate(labels)}
    subj_to_idx: Dict[str, int] = {s: i for i, s in enumerate(sorted(man["subject"].unique()))}

    X_list, y_list, g_list, F_list = [], [], [], []
    for _, row in man.iterrows():
        target = _target_column(row, cfg.task)
        if target in exclude_labels:
            continue
        path = os.path.join(raw_dir, str(row["file"]))
        rec = parse_txt(path, n_emg=cfg.n_emg, n_gyro=cfg.n_gyro)
        rec = trim_recording(rec, cfg.trim_sec)
        sig = process_recording(rec, cfg)                    # (T', C)
        wins = make_windows(sig, cfg.window_len, cfg.step_len)  # (n, win, C)
        if wins.shape[0] == 0:
            continue

        # метка каждого окна: по умолчанию — метка файла (движение)
        y_win = np.full(wins.shape[0], label_to_idx[target], dtype=np.int64)

        # число повторов для файла (ground-truth от пользователя), если задано
        n_rep = None
        if rep_counts:
            n_rep = rep_counts.get(str(row["file"]))

        # активность (кроме самих записей покоя): активные окна = движение,
        # тихие = либо выкидываем (active_only), либо помечаем rest (rest_from_quiet).
        # если задан n_rep — размечаем ТОЧНО по счёту всплесков, иначе по порогу.
        if (active_only or n_rep) and row["movement"] != rest_label:
            emg_f = _filtered_emg(rec, cfg)[:, :cfg.n_emg]
            if n_rep:
                mask, found = count_mask(emg_f, int(rec.fs), int(n_rep),
                                         smooth_ms=cfg.rep_smooth_ms, min_gap_ms=cfg.rep_min_gap_ms,
                                         prominence=cfg.rep_prominence)
                if found < int(n_rep):
                    print(f"    ! {row['file']}: задано {n_rep} повторов, найдено {found} "
                          f"(повтор в обрезке или слипся — сделай паузы длиннее)")
            else:
                mask = active_mask(emg_f, int(rec.fs), thr=thr)
            mask_rs = np.interp(np.linspace(0, len(mask) - 1, sig.shape[0]),
                                np.arange(len(mask)), mask.astype(np.float32)) > 0.5
            frac = window_active_fraction(mask_rs, cfg.window_len, cfg.step_len)
            active = frac >= active_frac
            # чистка по распайке: окна движения, где доминирует не та мышца, — на выброс
            keep_pin = (_pinout_keep(rec, cfg, str(row["movement"]), wins.shape[0])
                        if clean_pinout else np.ones(wins.shape[0], dtype=bool))
            if rest_from_quiet:
                y_win[~active] = label_to_idx[rest_label]   # тихие -> rest (учим покой)
                drop = active & ~keep_pin                    # выбрасываем только окна-движения
                wins, y_win = wins[~drop], y_win[~drop]
            else:
                keep = active & keep_pin
                wins, y_win = wins[keep], y_win[keep]        # тихие и «не та мышца» выкидываем
            if wins.shape[0] == 0:
                continue

        if cfg.n_feat:                                       # признаки окна (Hudgins + акс)
            F_list.append(np.stack([window_features(w, cfg.n_emg) for w in wins]))
        wins = np.transpose(wins, (0, 2, 1))                 # (n, C, win) для Conv1d
        g = subj_to_idx[str(row["subject"])]
        X_list.append(wins)
        y_list.append(y_win)
        g_list.append(np.full(wins.shape[0], g, dtype=np.int64))

    if not X_list:
        raise ValueError("Не получено ни одного окна — проверь файлы и длину window_sec.")

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    groups = np.concatenate(g_list, axis=0)
    F = np.concatenate(F_list, axis=0) if F_list else None
    return WindowedDataset(X=X, y=y, groups=groups, label_names=labels, F=F)


def save_npz(ds: WindowedDataset, path: str) -> None:
    np.savez_compressed(path, X=ds.X, y=ds.y, groups=ds.groups,
                        label_names=np.array(ds.label_names))


def load_npz(path: str) -> WindowedDataset:
    d = np.load(path, allow_pickle=True)
    return WindowedDataset(X=d["X"], y=d["y"], groups=d["groups"],
                           label_names=list(d["label_names"]))


class EMGWindowDataset(Dataset):
    """Обёртка над массивами окон для DataLoader (+опц. аугментация при обучении).

    Аугментации (как в литературе по sEMG — повышают устойчивость к смене сессии):
      - гауссов шум,
      - per-channel gain jitter (случайное усиление каждого канала — имитирует
        изменение контакта/амплитуды электрода между записями),
      - лёгкий сдвиг по времени (roll).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False,
                 noise: float = 0.05, gain_jitter: float = 0.2, max_shift: int = 20,
                 F: np.ndarray = None):
        self.X = torch.from_numpy(np.ascontiguousarray(X)).float()
        self.y = torch.from_numpy(np.ascontiguousarray(y)).long()
        # признаки окна: (N, n_feat) или пусто (0,) если не используются
        self.F = (torch.from_numpy(np.ascontiguousarray(F)).float() if F is not None
                  else torch.zeros(len(y), 0))
        self.augment = augment
        self.noise = noise
        self.gain_jitter = gain_jitter
        self.max_shift = max_shift

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        x = self.X[i]
        if self.augment:
            x = x + torch.randn_like(x) * self.noise                    # гауссов шум
            gain = 1.0 + (torch.rand(x.shape[0], 1) * 2 - 1) * self.gain_jitter
            x = x * gain                                                # усиление по каналам
            if self.max_shift > 0:                                      # сдвиг по времени
                s = int(torch.randint(-self.max_shift, self.max_shift + 1, (1,)))
                x = torch.roll(x, shifts=s, dims=1)
        return x, self.F[i], self.y[i]
