"""Чтение сырых txt-файлов с майки.

Формат строки (разделитель ';'):
    timestamp;emg1..emg8;gyrox;gyroy;gyroz;time_id;angle...
В данных встречаются лишние хвостовые колонки после time_id — читаем по индексам,
всё лишнее игнорируем.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class Recording:
    emg: np.ndarray          # (T, 8) float32
    gyro: np.ndarray         # (T, 3) float32
    fs: float                # оценённая частота дискретизации, Гц
    t_sec: np.ndarray        # (T,) время в секундах от начала записи


def _ts_to_seconds(ts: str) -> Optional[float]:
    """'HH:MM:SS.mmm' -> секунды. None, если не парсится."""
    try:
        h, m, s = ts.split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)
    except (ValueError, AttributeError):
        return None


def parse_txt(path: str, n_emg: int = 8, n_gyro: int = 3) -> Recording:
    """Разобрать один txt-файл в Recording.

    Колонки по индексам: 0=timestamp, 1..8=emg, 9..11=gyro, 12=time_id, далее — прочее.
    """
    emg_rows, gyro_rows, times = [], [], []
    with open(path, encoding="utf-8", errors="ignore") as f:
        header = f.readline()  # пропускаем шапку
        for line in f:
            parts = line.rstrip("\n").split(";")
            if len(parts) < 1 + n_emg + n_gyro:
                continue
            t = _ts_to_seconds(parts[0])
            try:
                emg = [float(parts[1 + i]) for i in range(n_emg)]
                gyro = [float(parts[1 + n_emg + i]) for i in range(n_gyro)]
            except ValueError:
                continue
            emg_rows.append(emg)
            gyro_rows.append(gyro)
            times.append(t)

    if not emg_rows:
        raise ValueError(f"Не удалось прочитать ни одной строки данных: {path}")

    emg = np.asarray(emg_rows, dtype=np.float32)
    gyro = np.asarray(gyro_rows, dtype=np.float32)
    t_sec = _build_time_axis(times, n=len(emg_rows))
    fs = _estimate_fs(t_sec)
    # переносим начало времени в 0
    t_sec = t_sec - t_sec[0]
    return Recording(emg=emg, gyro=gyro, fs=fs, t_sec=t_sec)


def trim_recording(rec: Recording, trim_sec: float) -> Recording:
    """Отрезать по trim_sec секунд с начала и конца записи (мусор надевания/возврата)."""
    if trim_sec <= 0:
        return rec
    n = int(round(trim_sec * rec.fs))
    if 2 * n >= len(rec.emg):
        return rec  # запись короче, чем обрезка — оставляем как есть
    sl = slice(n, len(rec.emg) - n)
    return Recording(emg=rec.emg[sl], gyro=rec.gyro[sl], fs=rec.fs,
                     t_sec=rec.t_sec[sl] - rec.t_sec[sl.start])


def _build_time_axis(times, n: int) -> np.ndarray:
    """Собрать монотонную ось времени; дыры/None заполняем линейно."""
    arr = np.array([np.nan if t is None else t for t in times], dtype=np.float64)
    if np.all(np.isnan(arr)):
        return np.arange(n, dtype=np.float64)  # частота неизвестна — условная сетка
    idx = np.arange(n)
    good = ~np.isnan(arr)
    arr = np.interp(idx, idx[good], arr[good])
    return arr


def _estimate_fs(t_sec: np.ndarray) -> float:
    """Оценка частоты по полному интервалу (устойчиво к дублям timestamp)."""
    span = t_sec[-1] - t_sec[0]
    if span <= 0:
        return 0.0
    return (len(t_sec) - 1) / span
