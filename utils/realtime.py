"""Распознавание в реальном времени из растущего txt-файла.

Идея: программа-регистратор дописывает строки в txt (возможно, с задержкой и
буферизацией, из-за чего файл приходится переоткрывать). Мы «следим» за файлом,
копим отсчёты в скользящий буфер и раз в step_sec прогоняем последнее окно через
модель + детектор снятой майки.

Препроцессинг окна тот же, что при обучении (bandpass/notch/resample/z-score),
причём z-score — по-оконный, поэтому окно можно обрабатывать независимо.
"""
from __future__ import annotations

import os
import socket
import time
from collections import deque
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch

from config import Config
from utils.io import Recording, _ts_to_seconds
from utils.preprocess import process_recording, make_windows
from utils.detector import ShirtOffDetector


# ---------- чтение растущего файла ----------

def parse_line(line: str, n_emg: int = 8, n_gyro: int = 3):
    """Строка txt -> (t_sec, emg[8], gyro[3]) или None, если не парсится."""
    p = line.rstrip("\n").split(";")
    if len(p) < 1 + n_emg + n_gyro:
        return None
    t = _ts_to_seconds(p[0])
    try:
        emg = [float(p[1 + i]) for i in range(n_emg)]
        gyro = [float(p[1 + n_emg + i]) for i in range(n_gyro)]
    except ValueError:
        return None
    return t, emg, gyro


def follow_txt(path: str, poll: float = 0.2, from_start: bool = False):
    """Генератор новых строк файла. Переоткрывает файл каждый цикл — это обходит
    буферизацию писателя и ловит перезапись/обрезку файла."""
    pos = 0 if from_start else None
    while True:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                if pos is None:                      # первый заход — встаём в конец
                    f.readline()                     # шапка
                    f.seek(0, os.SEEK_END)
                    pos = f.tell()
                else:
                    if os.path.getsize(path) < pos:  # файл обрезан/перезаписан
                        pos = 0
                        f.readline()                 # заново пропустить шапку
                    f.seek(pos)
                lines = f.readlines()
                pos = f.tell()
        except FileNotFoundError:
            time.sleep(poll)
            continue
        if lines:
            for ln in lines:
                yield ln
        else:
            time.sleep(poll)


def follow_udp(port: int = 6321, host: str = "0.0.0.0", bufsize: int = 65535):
    """Слушать UDP-поток и выдавать CSV-строки прибора (как в txt).

    Windows-отправитель читает txt как БАЙТЫ и шлёт чанками (~1400 б), поэтому строка
    может быть разрезана на границе пакета. Копим байты в буфер и режем по '\\n' —
    так строки собираются целиком. Строки-шапки (`timestamp;...`) отсеет parse_line.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))
    print(f"слушаю UDP :{port} (жду поток от прибора)...")
    buf = b""
    while True:
        data, _ = s.recvfrom(bufsize)
        buf += data
        while b"\n" in buf:
            raw, buf = buf.split(b"\n", 1)
            line = raw.decode("utf-8", errors="ignore").strip()
            if ";" in line:                # похоже на CSV-строку прибора
                yield line
        if len(buf) > 1 << 20:             # страховка от разрастания без переводов строк
            buf = buf[-4096:]


# ---------- классификатор реального времени ----------

class RealtimeClassifier:
    def __init__(self, model: torch.nn.Module, cfg: Config, label_names: List[str],
                 device: str = "cpu", off_detector: Optional[ShirtOffDetector] = None,
                 move_threshold: float = 65.0, rest_name: str = "rest",
                 emg_move_factor: float = 1.7, rest_hold: int = 2,
                 unknown_thr: float = 0.0, unknown_name: str = "move?"):
        self.model = model.to(device).eval()
        self.cfg = cfg
        self.names = label_names
        self.device = device
        self.off = off_detector or ShirtOffDetector()
        # покой = акс неподвижен И EMG тихий (акс на корпусе не видит локоть = curl)
        self.move_threshold = move_threshold
        self.rest_name = rest_name
        self.emg_move_factor = emg_move_factor
        self.rest_hold = rest_hold      # rest только после rest_hold подряд «тихих» окон (гистерезис)
        # движение есть, но уверенность < unknown_thr -> метка "move?" (неизвестное движение).
        # 0 = выключено (всегда берём самый вероятный класс).
        self.unknown_thr = unknown_thr
        self.unknown_name = unknown_name
        self._emg_base = None
        self._quiet_count = 0
        # clock-free замер отставания: смещение (локальное_monotonic − timestamp_прибора).
        # его бегущий минимум поглощает разницу часов + лучшую доставку; превышение над
        # ним = реальное отставание от «живого». Синхронизировать часы не нужно.
        self._off_min = None
        self._off_last = 0.0
        self._t_arr = 0.0
        self._off_drift = 3e-4      # медленный дрейф минимума вверх (адаптация)
        # буфер ~ (window_sec + запас) секунд; при 300 Гц с запасом до 400 Гц
        maxlen = int((cfg.window_sec + 0.5) * 400)
        self.emg = deque(maxlen=maxlen)
        self.gyro = deque(maxlen=maxlen)
        self.t = deque(maxlen=maxlen)

    def push(self, t: Optional[float], emg: list, gyro: list) -> None:
        self.emg.append(emg); self.gyro.append(gyro); self.t.append(t)
        if t is not None:
            now = time.monotonic()
            off = now - t                       # локальное время прихода − время прибора
            self._off_last = off
            self._t_arr = now
            self._off_min = off if self._off_min is None else min(off, self._off_min + self._off_drift)

    def latency_ms(self) -> int:
        """Отставание от «живого», мс (clock-free). ~0 когда данные идут свежо и ровно,
        растёт когда поток отстаёт/буферизуется. Не зависит от синхронности часов."""
        if self._off_min is None:
            return 0
        lag = (time.monotonic() - self._t_arr) + (self._off_last - self._off_min)
        return max(0, int(round(lag * 1000)))

    def _span_sec(self) -> float:
        ts = [x for x in self.t if x is not None]
        return (ts[-1] - ts[0]) if len(ts) >= 2 else 0.0

    def ready(self) -> bool:
        return self._span_sec() >= self.cfg.window_sec

    @torch.no_grad()
    def predict(self) -> Optional[Tuple[str, float, bool, dict]]:
        """Прогнать последнее окно. Возврат: (метка, уверенность, майка_снята, все_вероятности)."""
        if not self.ready():
            return None
        emg = np.asarray(self.emg, dtype=np.float32)
        gyro = np.asarray(self.gyro, dtype=np.float32)
        ts = np.asarray([x if x is not None else np.nan for x in self.t], dtype=np.float64)
        good = ~np.isnan(ts)
        fs = (good.sum() - 1) / (ts[good][-1] - ts[good][0]) if good.sum() >= 2 else 300.0

        # детектор снятой майки — по сырому акселерометру всего буфера
        shirt_off = self.off.is_off(gyro)

        # ПОКОЙ теперь отдельный класс модели (учится из тихих окон), поэтому
        # эвристический гейт (акс+EMG+пороги) больше НЕ нужен — модель сама скажет rest.

        rec = Recording(emg=emg, gyro=gyro, fs=float(fs),
                        t_sec=np.nan_to_num(ts - np.nanmin(ts)))
        sig = process_recording(rec, self.cfg)               # (T', C)
        wins = make_windows(sig, self.cfg.window_len, self.cfg.window_len)
        if wins.shape[0] == 0:
            return None
        x = torch.from_numpy(wins[-1].T[None]).float().to(self.device)  # (1, C, win)
        feat = None
        if getattr(self.cfg, "n_feat", 0):
            from utils.preprocess import window_features
            feat = torch.from_numpy(window_features(wins[-1], self.cfg.n_emg)[None]).float().to(self.device)
        probs = torch.softmax(self.model(x, feat), dim=1)[0].cpu().numpy()
        k = int(probs.argmax())
        conf = float(probs[k])
        allp = {n: float(probs[i]) for i, n in enumerate(self.names)}
        top = self.names[k]
        # --- ГЕЙТ ПОКОЯ по СЫРОЙ амплитуде (до нормировки) ---
        # нормировка (robust/zscore) на тихом окне раздувает шум до «движения», и модель
        # уверенно ошибается. Поэтому «покой ли» решаем ДО нормировки: если сырой сигнал
        # тихий (около адаптивной базы покоя) rest_hold окон подряд — форсируем rest.
        nwin = max(1, int(self.cfg.window_sec * fs))
        raw = emg[-nwin:]
        raw_env = float(np.abs(raw - raw.mean(0)).mean(0).max()) if len(raw) else 0.0
        if self._emg_base is None or raw_env < self._emg_base:
            self._emg_base = raw_env                       # быстро вниз к тишине
        else:
            self._emg_base += 0.002 * (raw_env - self._emg_base)   # медленно вверх (дрейф)
        if raw_env < self._emg_base * max(self.emg_move_factor, 1.05):
            self._quiet_count += 1
        else:
            self._quiet_count = 0
        if self._quiet_count >= self.rest_hold:
            return self.rest_name, float(allp.get(self.rest_name, conf)), shirt_off, allp
        # «неизвестное движение» — только если это НЕ покой и модель не уверена
        if self.unknown_thr > 0 and top != self.rest_name and conf < self.unknown_thr:
            top = self.unknown_name
        return top, conf, shirt_off, allp


def run_live(path: str, clf: RealtimeClassifier,
             on_result: Callable = None, poll: float = 0.2, from_start: bool = False):
    """Основной цикл: следим за файлом, раз в step_sec выдаём предсказание."""
    on_result = on_result or _default_print
    step_native = None
    since = 0
    for line in follow_txt(path, poll=poll, from_start=from_start):
        parsed = parse_line(line, clf.cfg.n_emg, clf.cfg.n_gyro)
        if parsed is None:
            continue
        clf.push(*parsed)
        since += 1
        if step_native is None and clf._span_sec() > 0.2:      # оценили частоту -> шаг в отсчётах
            fs = len([x for x in clf.t if x is not None]) / max(clf._span_sec(), 1e-6)
            step_native = max(1, int(clf.cfg.step_sec * fs))
        if step_native and since >= step_native:
            since = 0
            res = clf.predict()
            if res is not None:
                on_result(res)


def _default_print(res):
    label, conf, off, allp = res
    if off:
        print("майка снята")
    else:
        print(f"{label:8s}  ({conf:.0%})")
