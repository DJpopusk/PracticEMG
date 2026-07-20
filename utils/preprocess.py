"""Препроцессинг сырого EMG: фильтрация -> notch -> ресемпл -> нормализация -> окна.

Устройство майки пишет ~300 Гц (Найквист ~150 Гц), поэтому верхняя граница
полосового фильтра автоматически ограничивается, чтобы фильтр был корректным.
Гироскоп — это кинематика (низкие частоты), полосовой фильтр EMG к нему не
применяется: только ресемпл и (опц.) z-score.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, find_peaks
from math import gcd

from config import Config
from utils.io import Recording


def _safe_highcut(high: float, fs: float) -> float:
    """Не даём границе полосы упереться в Найквист."""
    nyq = fs / 2.0
    return float(min(high, 0.9 * nyq))


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 4) -> np.ndarray:
    """Полосовой Баттерворт с нулевой фазой (filtfilt). x: (T, C).

    high <= 0 или high >= Найквиста -> без верхней границы (highpass от low): пропускаем
    всё до потолка прибора. Иначе полоса [low, high] с защитой от упора в Найквист.
    """
    nyq = fs / 2.0
    low = max(1.0, low)
    if high <= 0 or high >= nyq:
        b, a = butter(order, low / nyq, btype="high")
    else:
        high = _safe_highcut(high, fs)
        low = min(low, high - 1.0)
        b, a = butter(order, [low / nyq, high / nyq], btype="band")
    # filtfilt по оси времени; padlen ограничиваем длиной сигнала
    padlen = min(3 * max(len(a), len(b)), x.shape[0] - 1)
    return filtfilt(b, a, x, axis=0, padlen=max(padlen, 0)).astype(np.float32)


def _lowband(x: np.ndarray, fs: float, low: float = 0.5, high: float = 5.0,
             order: int = 2) -> np.ndarray:
    """Низкочастотная полоса (медленный сдвиг уровня канала при движении). x: (T, C)."""
    nyq = fs / 2.0
    lo = max(0.1, low) / nyq
    hi = min(high, 0.9 * nyq) / nyq
    b, a = butter(order, [lo, hi], btype="band")
    padlen = min(3 * max(len(a), len(b)), x.shape[0] - 1)
    return filtfilt(b, a, x, axis=0, padlen=max(padlen, 0)).astype(np.float32)


def notch(x: np.ndarray, fs: float, freq: float = 50.0, q: float = 30.0) -> np.ndarray:
    """Режекторный фильтр на сетевую наводку. x: (T, C)."""
    if freq >= fs / 2.0:
        return x
    b, a = iirnotch(freq / (fs / 2.0), q)
    padlen = min(3 * max(len(a), len(b)), x.shape[0] - 1)
    return filtfilt(b, a, x, axis=0, padlen=max(padlen, 0)).astype(np.float32)


def resample_to(x: np.ndarray, fs_in: float, fs_out: int) -> np.ndarray:
    """Ресемпл (T, C) к частоте fs_out полифазным фильтром."""
    if fs_in <= 0 or abs(fs_in - fs_out) < 1e-6:
        return x.astype(np.float32)
    up = int(round(fs_out))
    down = int(round(fs_in))
    g = gcd(up, down)
    up, down = up // g, down // g
    return resample_poly(x, up, down, axis=0).astype(np.float32)


def zscore_per_channel(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """z-score по каждому каналу (столбцу) отдельно. x: (T, C).

    ВНИМАНИЕ: делит каждый канал на свой std -> СТИРАЕТ соотношение амплитуд между
    каналами (какая мышца громче). Устойчиво к дрейфу усиления, но теряет сигнал
    распайки. Альтернатива — robust_global_norm.
    """
    mu = x.mean(axis=0, keepdims=True)
    sd = x.std(axis=0, keepdims=True)
    return ((x - mu) / (sd + eps)).astype(np.float32)


def robust_global_norm(x: np.ndarray, eps: float = 1e-8, scale_channels=None) -> np.ndarray:
    """Амплитудо-сохраняющая нормировка: центрируем по каналам, но делим ВСЕ каналы
    на ОДИН общий масштаб -> соотношение амплитуд между каналами сохраняется
    (громкий бицепс остаётся громче тихой дельты). x: (T, C).

    Масштаб — медиана по каналам от их MAD: робастен к одному «сломанному» каналу
    с огромной амплитудой (медиана его игнорирует), в отличие от global-std.
    """
    med = np.median(x, axis=0, keepdims=True)
    xc = x - med
    mad_c = np.median(np.abs(xc), axis=0)          # (C,) масштаб каждого канала
    use = mad_c if scale_channels is None else mad_c[list(scale_channels)]  # игнор заглушённых
    s = float(np.median(use))                      # общий масштаб (робастно к выбросам)
    if s < eps:
        s = float(use.mean()) or 1.0
    return (xc / (s + eps)).astype(np.float32)


def process_recording(rec: Recording, cfg: Config) -> np.ndarray:
    """Полный препроцессинг одной записи. Возврат: (T', C) на частоте cfg.fs_target."""
    emg = bandpass(rec.emg, rec.fs, cfg.band_low, cfg.band_high, cfg.filter_order)
    emg = notch(emg, rec.fs, cfg.notch_freq, cfg.notch_q)
    emg = resample_to(emg, rec.fs, cfg.fs_target)
    keep = [c for c in range(emg.shape[1]) if c not in cfg.mute_emg]   # каналы для масштаба
    if cfg.zscore:
        emg = (robust_global_norm(emg, scale_channels=keep) if cfg.norm == "robust"
               else zscore_per_channel(emg))
    if cfg.mute_emg:
        emg[:, list(cfg.mute_emg)] = 0.0            # заглушить шумные каналы на входе модели

    parts = [emg]
    if getattr(cfg, "use_low", False):
        # низкочастотный блок 0.5-5 Гц: медленный сдвиг уровня канала при движении
        lo = _lowband(rec.emg, rec.fs, cfg.low_band_low, cfg.low_band_high)
        lo = resample_to(lo, rec.fs, cfg.fs_target)
        if cfg.zscore:
            lo = zscore_per_channel(lo)              # каждый канал к своему масштабу
        if cfg.mute_emg:
            lo[:, list(cfg.mute_emg)] = 0.0
        parts.append(lo)
    if cfg.use_gyro:
        gyro = resample_to(rec.gyro, rec.fs, cfg.fs_target)
        if cfg.zscore:
            gyro = robust_global_norm(gyro)   # общий масштаб на 3 оси — сохраняет НАПРАВЛЕНИЕ
        parts.append(gyro)                     # (различает lateral вбок vs press вперёд-вверх)
    n = min(p.shape[0] for p in parts)              # выравниваем длину
    return np.concatenate([p[:n] for p in parts], axis=1)


def window_features(win: np.ndarray, n_emg: int = 8) -> np.ndarray:
    """Признаки окна (Hudgins по EMG-каналам + направление акселерометра).
    win: (T, C) — окно в порядке (время, канал), первые n_emg = EMG-полоса, последние 3 = акс.
    Возврат: вектор [MAV, WL, ZC, SSC (по n_emg каналов) + среднее по 3 осям акс]."""
    e = win[:, :n_emg]
    mav = np.abs(e).mean(0)
    wl = np.abs(np.diff(e, axis=0)).sum(0)
    zc = (np.diff(np.sign(e), axis=0) != 0).sum(0).astype(np.float32)
    d = np.diff(e, axis=0)
    ssc = (np.diff(np.sign(d), axis=0) != 0).sum(0).astype(np.float32)
    accel = win[:, -3:].mean(0) if win.shape[1] >= n_emg + 3 else np.zeros(3, np.float32)
    return np.concatenate([mav, wl, zc, ssc, accel]).astype(np.float32)


def activity_envelope(emg: np.ndarray, fs: int, smooth_ms: float = 150.0) -> np.ndarray:
    """Огибающая активности EMG: |сигнал| -> сглаживание -> МАКСИМУМ по каналам.

    Максимум (а не среднее): curl = только бицепс, среднее по 8 каналам его размывает,
    и активные окна не отличаются от тихих. emg: (T, n_emg). Возврат: (T,).
    """
    rect = np.abs(emg)
    w = max(1, int(round(smooth_ms * 1e-3 * fs)))
    kernel = np.ones(w) / w
    env = np.stack([np.convolve(rect[:, c], kernel, mode="same") for c in range(rect.shape[1])], axis=1)
    return env.max(axis=1).astype(np.float32)


def activity_threshold(env: np.ndarray, low_pct: float = 10, high_pct: float = 90,
                       alpha: float = 0.35) -> float:
    """Адаптивный порог между «фоном» и «пиком» активности.

    Берём перцентили огибающей (устойчиво к выбросам) и ставим порог на долю alpha
    от фона к пику: thr = p_low + alpha*(p_high - p_low).
    """
    lo = np.percentile(env, low_pct)
    hi = np.percentile(env, high_pct)
    return float(lo + alpha * (hi - lo))


def calibrate_threshold(rest_emg: np.ndarray, fs: int, smooth_ms: float = 150.0,
                        k: float = 3.0) -> float:
    """Абсолютный порог активности по записи НАДЕТОГО покоя: mean + k*std огибающей.

    Именно это разделяет движение и покой между файлами: относительный (по-файловый)
    порог так не умеет.
    """
    env = activity_envelope(rest_emg, fs, smooth_ms)
    return float(env.mean() + k * env.std())


def active_mask(emg: np.ndarray, fs: int, smooth_ms: float = 150.0,
                alpha: float = 0.35, min_dur_ms: float = 200.0,
                thr: float | None = None) -> np.ndarray:
    """Булева маска (T,): True там, где есть движение.

    thr задан  -> абсолютный порог (рекомендуется, см. calibrate_threshold);
    thr = None -> адаптивный по-файловый порог (только внутри одного файла).
    Короткие всплески/провалы короче min_dur_ms убираются (гистерезис по длине).
    """
    env = activity_envelope(emg, fs, smooth_ms)
    if thr is None:
        thr = activity_threshold(env, alpha=alpha)
    mask = env > thr
    return _remove_short_runs(mask, int(round(min_dur_ms * 1e-3 * fs)))


def _env_peaks(env: np.ndarray, fs: int, gap_ms: float, prominence: float):
    """Пики огибающей: distance=gap, prominence=доля динамич. диапазона (p95−p20)."""
    baseline = float(np.percentile(env, 20))
    peak_hi = float(np.percentile(env, 95))
    dist = max(1, int(round(gap_ms * 1e-3 * fs)))
    prom = max(1e-6, (peak_hi - baseline) * prominence)
    return find_peaks(env, distance=dist, prominence=prom)


def _auto_gap(env: np.ndarray, fs: int, lo: int, hi: int, prominence: float,
              gap_lo: float = 300.0, gap_hi: float = 5000.0, iters: int = 30) -> float:
    """Подобрать min_gap так, чтобы число пиков попало в [lo,hi]. Число пиков монотонно
    падает с ростом зазора, поэтому бинарный поиск. Это надёжнее автокорреляции при
    переменном темпе: опирается на ИЗВЕСТНЫЙ диапазон повторов, а не угадывает период.
    Возврат: gap в мс (ближайшая граница, если диапазон недостижим)."""
    n = lambda g: len(_env_peaks(env, fs, g, prominence)[0])
    if n(gap_lo) < lo:              # даже при мин. зазоре пиков мало — мельче некуда
        return gap_lo
    if n(gap_hi) > hi:              # даже при макс. зазоре пиков много
        return gap_hi
    for _ in range(iters):
        g = 0.5 * (gap_lo + gap_hi)
        c = n(g)
        if c > hi:
            gap_lo = g              # пиков много -> увеличить зазор
        elif c < lo:
            gap_hi = g              # пиков мало -> уменьшить зазор
        else:
            return g
    return 0.5 * (gap_lo + gap_hi)


def count_mask(emg: np.ndarray, fs: int, n_reps: int, smooth_ms: float = 300.0,
               rest_frac: float = 0.3, min_gap_ms: float = 1800.0, min_dur_ms: float = 200.0,
               prominence: float = 0.15, auto_gap: bool = True) -> tuple[np.ndarray, int]:
    """Разметка активности по ИЗВЕСТНОМУ числу повторов n_reps (ground-truth от пользователя).

    Вместо угадывания порога берём N самых выраженных всплесков огибающей и растим
    каждый до спада — метки движение/rest получаются точными, а не «что порог посчитал».
    auto_gap=True: зазор между пиками подбирается ПОД файл, чтобы пиков было ~n_reps
    (устойчиво к разному темпу записи), иначе берётся фикс. min_gap_ms.

    Возврат: (mask (T,) bool — True=движение, найденное_число_всплесков).
    Если найдено < N — вернём что нашли (вызывающий предупредит: повтор в обрезке/слипся).
    """
    env = activity_envelope(emg, fs, smooth_ms)
    T = len(env)
    mask = np.zeros(T, dtype=bool)
    if n_reps <= 0 or T == 0:
        return mask, 0
    baseline = float(np.percentile(env, 20))
    gap = _auto_gap(env, fs, n_reps, n_reps + 3, prominence) if auto_gap else min_gap_ms
    peaks, props = _env_peaks(env, fs, gap, prominence)
    if len(peaks) == 0:
        return mask, 0
    # берём N самых выраженных, дальше идём слева направо по времени
    order = np.argsort(props["prominences"])[::-1][:n_reps]
    sel = np.sort(peaks[order])
    for i, p in enumerate(sel):
        thr = baseline + rest_frac * (env[p] - baseline)   # порог спада ЭТОГО всплеска
        left_lim = 0 if i == 0 else (sel[i - 1] + p) // 2   # не залезаем в соседний повтор
        right_lim = T - 1 if i == len(sel) - 1 else (sel[i + 1] + p) // 2
        l = p
        while l > left_lim and env[l] > thr:
            l -= 1
        r = p
        while r < right_lim and env[r] > thr:
            r += 1
        mask[l:r + 1] = True
    mask = _remove_short_runs(mask, int(round(min_dur_ms * 1e-3 * fs)))
    return mask, int(len(sel))


def estimate_rep_count(emg: np.ndarray, fs: int, smooth_ms: float = 300.0,
                       min_gap_ms: float = 1800.0, prominence: float = 0.15,
                       target: tuple | None = None) -> int:
    """Авто-оценка числа повторов (подсказка при вводе). target=(lo,hi): подстроить зазор
    под ожидаемый диапазон (надёжно при переменном темпе). None: фикс. min_gap_ms."""
    env = activity_envelope(emg, fs, smooth_ms)
    if len(env) == 0:
        return 0
    gap = _auto_gap(env, fs, target[0], target[1], prominence) if target else min_gap_ms
    return int(len(_env_peaks(env, fs, gap, prominence)[0]))


def window_active_fraction(mask: np.ndarray, win: int, step: int) -> np.ndarray:
    """Доля активных отсчётов в каждом окне -> (n_win,)."""
    T = len(mask)
    if T < win:
        return np.empty(0, dtype=np.float32)
    starts = range(0, T - win + 1, step)
    return np.array([mask[s:s + win].mean() for s in starts], dtype=np.float32)


def _remove_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Убрать участки True и False короче min_len (сглаживание маски)."""
    if min_len <= 1:
        return mask
    out = mask.copy()
    n = len(mask)
    i = 0
    while i < n:
        j = i
        while j < n and out[j] == out[i]:
            j += 1
        if j - i < min_len and i > 0:      # короткий участок -> прилепляем к соседу слева
            out[i:j] = out[i - 1]
        i = j
    return out


def make_windows(x: np.ndarray, win: int, step: int) -> np.ndarray:
    """Нарезка (T, C) на окна -> (n_win, win, C). Хвост короче окна отбрасывается."""
    T = x.shape[0]
    if T < win:
        return np.empty((0, win, x.shape[1]), dtype=np.float32)
    starts = range(0, T - win + 1, step)
    return np.stack([x[s:s + win] for s in starts], axis=0).astype(np.float32)
