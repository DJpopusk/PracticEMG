"""Экспорт ключевых графиков проекта в PNG для вставки в отчёты (report_images/).

Запуск:  python scripts/export_figures.py
Генерирует: сигнал до/после фильтра + спектр, огибающая с повторами, RMS по каналам,
матрица ошибок и кривая обучения (из чекпойнта, если есть LOSO).
"""
import os, sys, glob
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import Config
from utils.io import parse_txt, trim_recording
from utils.dataset import _filtered_emg
from utils.preprocess import activity_envelope, _env_peaks, _auto_gap
from utils.checkpoint import load_eval
from numpy.fft import rfft, rfftfreq

OUT = os.path.join(os.path.dirname(__file__), "..", "report_images")
os.makedirs(OUT, exist_ok=True)
cfg = Config(); cfg.task = "movement_side"
S = os.path.expanduser("~/Downloads/sessions")


def _first(patterns):
    for p in patterns:
        g = sorted(glob.glob(os.path.join(S, p)))
        if g:
            return g[0]
    return None


def fig_signal():
    f = _first(["curl14_l*.txt", "curl*_l*.txt", "curl*.txt"])
    if not f:
        return
    rec = trim_recording(parse_txt(f, n_emg=8, n_gyro=3), cfg.trim_sec)
    fs = int(rec.fs); raw = rec.emg[:, 4]; filt = _filtered_emg(rec, cfg)[:, 4]
    t = np.arange(len(raw)) / fs
    fig, ax = plt.subplots(2, 1, figsize=(11, 4.5), sharex=True)
    ax[0].plot(t, raw, lw=.4); ax[0].set_title("Сырой EMG (emg5, бицепс)"); ax[0].set_ylabel("сырое")
    ax[1].plot(t, filt, lw=.4, color="C1"); ax[1].set_title("После bandpass 20–135 Гц + notch 50 Гц")
    ax[1].set_xlabel("время, с"); ax[1].set_xlim(10, 25)
    plt.tight_layout(); plt.savefig(f"{OUT}/01_signal.png", dpi=130); plt.close()

    plt.figure(figsize=(9, 3.5))
    for sig, lab in [(rec.emg[:, 4], "сырой"), (filt, "фильтр 20–135")]:
        fr = rfftfreq(len(sig), 1 / fs); P = np.abs(rfft(sig * np.hanning(len(sig))))
        plt.semilogy(fr, P + 1e-6, lw=.8, label=lab)
    plt.axvline(20, ls="--", c="gray"); plt.axvline(0.9 * fs / 2, ls="--", c="gray")
    plt.xlim(0, fs / 2); plt.xlabel("Гц"); plt.ylabel("|спектр|"); plt.legend()
    plt.title("Спектр до/после фильтрации"); plt.tight_layout()
    plt.savefig(f"{OUT}/02_spectrum.png", dpi=130); plt.close()


def fig_envelope():
    f = _first(["curl14_l*.txt", "curl*_l*.txt", "curl*.txt"])
    if not f:
        return
    rec = trim_recording(parse_txt(f, n_emg=8, n_gyro=3), cfg.trim_sec)
    fs = int(rec.fs); emg = _filtered_emg(rec, cfg)[:, :8]
    env = activity_envelope(emg, fs, cfg.rep_smooth_ms)
    gap = _auto_gap(env, fs, cfg.rep_target_lo, cfg.rep_target_hi, cfg.rep_prominence)
    peaks, _ = _env_peaks(env, fs, gap, cfg.rep_prominence)
    te = np.arange(len(env)) / fs
    plt.figure(figsize=(12, 3.2))
    plt.plot(te, env, lw=.7); plt.plot(peaks / fs, env[peaks], "rv", ms=5)
    plt.title(f"Огибащая активности + {len(peaks)} повторов (авто-подбор зазора {gap:.0f} мс)")
    plt.xlabel("время, с"); plt.tight_layout()
    plt.savefig(f"{OUT}/03_envelope_reps.png", dpi=130); plt.close()


def fig_rms():
    labels = [f"emg{i+1}" for i in range(8)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharey=True)
    ok = False
    for ax, mv in zip(axes, ["curl", "lateral", "press"]):
        f = _first([f"{mv}14_l*.txt", f"{mv}*_l*.txt", f"{mv}*.txt"])
        if not f:
            continue
        rec = trim_recording(parse_txt(f, n_emg=8, n_gyro=3), cfg.trim_sec)
        rms = np.sqrt((_filtered_emg(rec, cfg)[:, :8] ** 2).mean(0))
        colors = ["#4c72b0" if i % 2 == 0 else "#dd8452" for i in range(8)]
        ax.bar(labels, rms, color=colors); ax.set_title(mv); ax.tick_params(axis="x", rotation=45)
        ok = True
    if not ok:
        plt.close(); return
    axes[0].set_ylabel("RMS")
    fig.suptitle("RMS по каналам (синий = нечёт/правые, оранжевый = чёт/левые)")
    plt.tight_layout(); plt.savefig(f"{OUT}/04_rms_channels.png", dpi=130); plt.close()


def fig_checkpoint():
    ck = os.path.join(os.path.dirname(__file__), "..", "data", "models", "cnn_transformer.pt")
    if not os.path.exists(ck):
        return
    ev = load_eval(ck); names = ev["label_names"]
    cm = np.array(ev.get("confusion") or [])
    if cm.size:
        mv = [n for n in names if n != "rest"]; k = len(mv)
        c = cm[:k, :k].astype(float); cn = c / c.sum(1, keepdims=True).clip(1) * 100
        plt.figure(figsize=(6.5, 5.5)); plt.imshow(cn, cmap="Blues", vmin=0, vmax=100)
        plt.xticks(range(k), mv, rotation=45, ha="right"); plt.yticks(range(k), mv)
        for i in range(k):
            for j in range(k):
                plt.text(j, i, f"{cn[i,j]:.0f}", ha="center", va="center",
                         color="white" if cn[i, j] > 50 else "black", fontsize=8)
        plt.xlabel("предсказано"); plt.ylabel("истинно")
        plt.title("Матрица ошибок (% по строке), LOSO"); plt.tight_layout()
        plt.savefig(f"{OUT}/05_confusion.png", dpi=130); plt.close()
    curve = ev.get("learning_curve") or {}
    if curve:
        xs = sorted(curve, key=lambda x: int(x)); ys = [curve[x] for x in xs]
        plt.figure(figsize=(7, 4)); plt.plot([int(x) for x in xs], ys, "o-")
        plt.axhline(1 / len(names), ls="--", c="gray", label="случайно")
        plt.xlabel("число обучающих сессий"); plt.ylabel("точность (movement-only)")
        plt.ylim(0, 1); plt.legend(); plt.grid(alpha=.3); plt.title("Кривая обучения")
        plt.tight_layout(); plt.savefig(f"{OUT}/06_learning_curve.png", dpi=130); plt.close()
    loso = ev.get("loso") or {}
    if loso:
        ks = list(loso.keys()); acc = [loso[k2]["accuracy"] for k2 in ks]
        plt.figure(figsize=(9, 3.5)); plt.bar(ks, acc, color="#4c72b0")
        plt.axhline(np.mean(acc), ls="--", c="r", label=f"среднее {np.mean(acc):.3f}")
        plt.ylim(0, 1); plt.ylabel("move-acc"); plt.xticks(rotation=45)
        plt.legend(); plt.title("LOSO по сессиям"); plt.tight_layout()
        plt.savefig(f"{OUT}/07_loso.png", dpi=130); plt.close()


def fig_per_config():
    """Матрица ошибок и LOSO по сессиям отдельно для каждой конфигурации (для Приложения А).

    Рисуется из чекпойнта конфигурации, поэтому после переобучения картинки в статье
    обновляются вместе с числами (раньше делались вручную и отставали от модели).
    """
    made = []
    for cfgname in ("triceps", "wide"):
        ck = os.path.join(os.path.dirname(__file__), "..", "data", "models",
                          f"cnn_transformer_{cfgname}.pt")
        if not os.path.exists(ck):
            continue
        ev = load_eval(ck); names = ev["label_names"]
        cm = np.array(ev.get("confusion") or [])
        if cm.size:
            mv = [n for n in names if n != "rest"]; k = len(mv)
            c = cm[:k, :k].astype(float); cn = c / c.sum(1, keepdims=True).clip(1) * 100
            plt.figure(figsize=(6.5, 5.5)); plt.imshow(cn, cmap="Blues", vmin=0, vmax=100)
            plt.xticks(range(k), mv, rotation=45, ha="right"); plt.yticks(range(k), mv)
            for i in range(k):
                for j in range(k):
                    plt.text(j, i, f"{cn[i,j]:.0f}", ha="center", va="center",
                             color="white" if cn[i, j] > 50 else "black", fontsize=8)
            plt.xlabel("предсказано"); plt.ylabel("истинно")
            plt.title(f"Матрица ошибок (% по строке), LOSO — {cfgname}"); plt.tight_layout()
            plt.savefig(f"{OUT}/confusion_{cfgname}.png", dpi=130); plt.close()
            made.append(f"confusion_{cfgname}.png")
        loso = ev.get("loso") or {}
        if loso:
            ks = sorted(loso); acc = [loso[k2]["accuracy"] for k2 in ks]
            plt.figure(figsize=(9, 3.5)); plt.bar(ks, acc, color="#4c72b0")
            plt.axhline(np.mean(acc), ls="--", c="r", label=f"среднее {np.mean(acc):.3f}")
            plt.ylim(0, 1); plt.ylabel("move-acc"); plt.xticks(rotation=45)
            plt.legend(); plt.title(f"LOSO по сессиям — {cfgname}"); plt.tight_layout()
            plt.savefig(f"{OUT}/loso_{cfgname}.png", dpi=130); plt.close()
            made.append(f"loso_{cfgname}.png")
    return made


if __name__ == "__main__":
    fig_signal(); fig_envelope(); fig_rms(); fig_checkpoint()
    upd = fig_per_config()
    print("PNG сохранены в", os.path.abspath(OUT))
    for f in sorted(glob.glob(f"{OUT}/*.png")):
        mark = "  (обновлено)" if os.path.basename(f) in upd else ""
        print("  ", os.path.basename(f) + mark)
