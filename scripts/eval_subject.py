"""Проверка модели на данных ДРУГОГО человека: без дообучения и с дообучением на 1 сессии.

Две честные метрики переносимости (movement-only, как в LOBO):
  - ZERO-SHOT   — обученная модель как есть, тест на всех сессиях нового человека;
  - FEW-SHOT    — дообучили на ОДНОЙ его сессии, тест на остальных.
Разница показывает, сколько даёт быстрая калибровка под нового пользователя.

Запуск:
    python scripts/eval_subject.py --model data/models/cnn_transformer.pt \
        --subject-dir ~/Downloads/person2 [--adapt-session L14] [--finetune-epochs 15] [--clean]
"""
from __future__ import annotations

import argparse
import copy
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
from sklearn.model_selection import train_test_split

from utils.checkpoint import load_checkpoint
from utils.dataset import build_dataset, EMGWindowDataset
from utils.train import train_model, compute_class_weights, pick_device
from utils.evaluate import movement_only
from utils.metrics import confusion
from scripts.train import (discover, make_manifests, MOVES, _combine, _class_weights,
                           _parse_sessions)


def _build_sessions(sessions, raw_dir, cfg, names, rep_counts, clean):
    mans, rest_man = make_manifests(sessions, raw_dir)
    DS = {s: build_dataset(c, raw_dir, cfg, label_names=names, active_only=True,
                           rest_from_quiet=True, active_calib="file",
                           rep_counts=rep_counts, clean_pinout=clean)
          for s, c in mans.items()}
    rest_ds = build_dataset(rest_man, raw_dir, cfg, label_names=names) if rest_man else None
    return DS, rest_ds


def _avg_movement(model, DS, names, dev, skip=None):
    accs, cm = {}, np.zeros((len(names), len(names)), dtype=int)
    for s in sorted(DS):
        if s == skip:
            continue
        met, yt, yp = movement_only(model, EMGWindowDataset(DS[s].X, DS[s].y), names, device=dev)
        accs[s] = met["accuracy"]
        cm += confusion(yt, yp, len(names))
    return accs, cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="data/models/cnn_transformer.pt")
    ap.add_argument("--subject-dir", required=True, help="папка с сессиями нового человека")
    ap.add_argument("--sessions", default=None, help="фильтр номеров сессий, напр. '1-5'")
    ap.add_argument("--adapt-session", default=None, help="какую сессию взять на дообучение (по умолч. первую)")
    ap.add_argument("--finetune-epochs", type=int, default=15)
    ap.add_argument("--finetune-lr", type=float, default=3e-4, help="меньше, чем при обучении с нуля")
    ap.add_argument("--clean", action="store_true", help="чистка по распайке (как при обучении)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    model, cfg, names = load_checkpoint(args.model, device="cpu")
    if args.device:
        cfg.device = args.device
    dev = pick_device(cfg.device)
    model.to(dev).eval()
    rest_idx = names.index("rest") if "rest" in names else len(names) - 1
    print(f"Модель: {args.model} | классы: {names} | нормировка={cfg.norm}")

    sessions, file_counts = discover(args.subject_dir)
    if args.sessions:
        keep = _parse_sessions(args.sessions)
        sessions = {k: v for k, v in sessions.items() if int(re.sub(r"\D", "", k) or 0) in keep}
    if not sessions:
        print("Не нашёл сессий у нового человека (проверь имена curl/lateral/press).")
        return
    print(f"Сессии нового человека: {sorted(sessions)}")

    DS, rest_ds = _build_sessions(sessions, args.subject_dir, cfg, names, file_counts, args.clean)
    nmov = len([n for n in names if n != "rest"])

    # --- ZERO-SHOT ---
    print("\n=== ZERO-SHOT (без дообучения) ===")
    accs0, cm0 = _avg_movement(model, DS, names, dev)
    for s, a in accs0.items():
        print(f"  сессия {s}: move-acc={a:.3f}")
    avg0 = float(np.mean(list(accs0.values())))
    print(f"  СРЕДНЕЕ zero-shot: {avg0:.3f}  (случайно={1/nmov:.2f})")

    # --- FEW-SHOT (дообучение на 1 сессии) ---
    if len(DS) < 2:
        print("\nДля few-shot нужно ≥2 сессий нового человека (одна на калибровку, others на тест).")
        return
    adapt = args.adapt_session if args.adapt_session in DS else sorted(DS)[0]
    print(f"\n=== FEW-SHOT (дообучение на сессии {adapt}, {args.finetune_epochs} эпох) ===")
    Xa, ya, _ = _combine([DS[adapt]], rest_ds, rest_idx)
    it, iv = train_test_split(np.arange(len(ya)), test_size=0.15, stratify=ya, random_state=42)
    ft = copy.deepcopy(model)
    cfg_ft = copy.deepcopy(cfg)
    cfg_ft.lr = args.finetune_lr
    cfg_ft.max_epochs = args.finetune_epochs
    cfg_ft.patience = args.finetune_epochs
    train_model(ft, EMGWindowDataset(Xa[it], ya[it], augment=True), EMGWindowDataset(Xa[iv], ya[iv]),
                cfg_ft, class_weights=_class_weights(ya, len(names), rest_idx, 1.6), verbose=False)
    accs1, cm1 = _avg_movement(ft, DS, names, dev, skip=adapt)   # тест на ОСТАЛЬНЫХ сессиях
    for s, a in accs1.items():
        print(f"  сессия {s}: move-acc={a:.3f}")
    avg1 = float(np.mean(list(accs1.values())))
    print(f"  СРЕДНЕЕ few-shot: {avg1:.3f}")

    # --- итог ---
    print("\n===== ПЕРЕНОСИМОСТЬ НА НОВОГО ЧЕЛОВЕКА =====")
    print(f"  zero-shot (без дообучения):        {avg0:.3f}")
    print(f"  few-shot  (калибровка 1 сессией):  {avg1:.3f}   (прирост {avg1 - avg0:+.3f})")
    mv = [n for n in names if n != "rest"]
    print("\n  Матрица ошибок few-shot (истина\\пред):", "  ".join(m[:8] for m in mv))
    for i, n in enumerate(mv):
        row = cm1[i][:len(mv)]
        tot = row.sum()
        if tot:
            print(f"    {n[:12]:>12} {row}  rec={row[i]/tot:.2f}")


if __name__ == "__main__":
    main()
