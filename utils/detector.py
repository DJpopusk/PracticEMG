"""Детектор «майка снята» по гироскопу.

Ключевое наблюдение: снятая майка лежит неподвижно -> разброс гироскопа почти нулевой
(std ~7-20), а надетая (даже в покое) даёт микродвижения от дыхания/позы (std ~190+).
Разделение с запасом ~×10 и не зависит от посадки электродов, поэтому надёжнее, чем
по амплитуде EMG.
"""
from __future__ import annotations

import numpy as np


class ShirtOffDetector:
    """is_off(gyro_window) -> True, если майка снята.

    threshold подобран между off (~20) и надетым (~190). gyro_window: (T, 3).
    """

    def __init__(self, threshold: float = 60.0):
        self.threshold = threshold

    def gyro_activity(self, gyro: np.ndarray) -> float:
        """Средний по осям разброс гироскопа в окне."""
        return float(np.std(gyro, axis=0).mean())

    def is_off(self, gyro: np.ndarray) -> bool:
        return self.gyro_activity(gyro) < self.threshold
