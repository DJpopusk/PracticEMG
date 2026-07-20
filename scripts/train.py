"""Обучение модели движений с авто-поиском файлов по именам.

Ищет в папке файлы вида {движение}{номер_сессии}.txt, например:
    curl.txt, curl2.txt, curl3.txt, lateral.txt, press2.txt, rest.txt ...
(понимает и русские имена: сгиб/отвод/поднятие/покой).

Обучает классификатор движений (curl/lateral/press), покой в реальном времени
ловится отдельно по неподвижности акселерометра. Сохраняет чекпойнт для Unity и
печатает честную оценку (leave-one-session-out).

Запуск из папки проекта:
    python scripts/train.py                       # берёт ~/Downloads
    python scripts/train.py --raw-dir ~/Downloads --out data/models/cnn_transformer.pt
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import Config
from utils.io import parse_txt, trim_recording
from utils.preprocess import bandpass, notch, estimate_rep_count
from utils.dataset import build_dataset, EMGWindowDataset

REP_COUNTS_PATH = "data/rep_counts.json"
from utils.train import (seed_everything, train_model, evaluate, compute_class_weights,
                         pick_device)
from utils.metrics import confusion
from utils.checkpoint import save_checkpoint
from models import CNNTransformer

# имя в файле -> класс движения (новый протокол — английские имена)
KEYS = {"curl": "curl", "lateral": "lateral", "press": "press", "rest": "rest"}
# маркер стороны в имени (после движения, через '_'). Без маркера = правая.
SIDES = {"l": "left", "r": "right", "left": "left", "right": "right",
         "лев": "left", "прав": "right"}
MOVES = ["curl", "lateral", "press"]   # что классифицируем (покой ловится гейтом)


def discover(raw_dir: str):
    """Найти файлы и сгруппировать по сессиям стороны.

    Имя: {движение}[_сторона]{номер}[_x{повторы}].txt
        curl3=правая №3, curl_l2=левая №2, curl_l2_x45=та же + разметка «45 повторов».
    Маркер '_x45' (или 'x45') в конце = ГРУНД-ТРУС число повторов (частичная разметка):
        файлы с ним размечаются по счёту, без него — по порогу/авто.
    Возврат: (sessions={ключ: {side, files:{движение: путь}}}, counts={имя_файла: N}).
    """
    sessions, counts = {}, {}
    for path in sorted(os.listdir(raw_dir)):
        if not path.endswith(".txt"):
            continue
        base = path[:-4].lower()
        m = re.search(r"_?x(\d+)$", base)         # маркер числа повторов в конце имени
        if m:
            counts[path] = int(m.group(1))
            base = base[:m.start()]               # убрать маркер перед разбором стороны/номера
        # движение — по префиксу (curl/lateral/press/rest, они не префиксы друг друга)
        word = next((k for k in KEYS if base.startswith(k)), None)
        if word is None:
            continue
        rest = base[len(word):]                 # напр. "2_l", "_l", "4l", "3", ""
        nums = re.findall(r"\d+", rest)
        sess = int(nums[0]) if nums else 1
        tail = re.sub(r"[\d_]", "", rest)         # буквы-маркеры стороны: "l"/"r"/"left"/""
        side = SIDES.get(tail, "right")           # без маркера = правая
        key = f"{'L' if side == 'left' else 'R'}{sess}"
        d = sessions.setdefault(key, {"side": side, "files": {}})
        d["files"][KEYS[word]] = path
    return sessions, counts


def _parse_sessions(spec: str) -> set:
    """'14-18' -> {14..18};  '14,1
    5,18' -> {14,15,18}."""
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


def make_manifests(sessions, raw_dir):
    """Манифесты: по одному на сессию (ТОЛЬКО движения) + один общий на покой.

    rest НЕ привязан к сессиям — все rest-файлы в общий пул (отдельный набор).
    Возврат: (move_manifests={ключ: csv}, rest_manifest=csv|None).
    """
    os.makedirs("data", exist_ok=True)
    move_out, rest_rows = {}, []
    for key, info in sorted(sessions.items()):
        moves = [{"file": f, "subject": "s01", "movement": cls, "side": info["side"]}
                 for cls, f in info["files"].items() if cls in MOVES]
        if "rest" in info["files"]:
            rest_rows.append({"file": info["files"]["rest"], "subject": "s01",
                              "movement": "rest", "side": "none"})
        if moves:
            csv = f"data/manifest_auto_{key}.csv"
            pd.DataFrame(moves).to_csv(csv, index=False)
            move_out[key] = csv
    rest_csv = None
    if rest_rows:
        rest_csv = "data/manifest_auto_REST.csv"
        pd.DataFrame(rest_rows).to_csv(rest_csv, index=False)
    return move_out, rest_csv


def _balance_rest(X, y, groups, F, rest_idx, ratio=1.5):
    """Сбалансировать rest к движениям (несёт с собой groups и признаки F). Ограничиваем
    rest сверху до ratio*медианы окон движений (или досэмплим, если мало)."""
    def take(idx):
        return X[idx], y[idx], groups[idx], (F[idx] if F is not None else None)
    counts = np.bincount(y, minlength=rest_idx + 1)
    mov = np.array([c for i, c in enumerate(counts) if i != rest_idx and c > 0])
    if len(mov) == 0:
        return X, y, groups, F
    target = max(1, int(ratio * np.median(mov)))
    n_rest = int(counts[rest_idx])
    rng = np.random.RandomState(42)
    rest_pos = np.where(y == rest_idx)[0]
    other = np.where(y != rest_idx)[0]
    if n_rest > target:                                   # покоя слишком много -> проредить
        keep = rng.choice(rest_pos, target, replace=False)
    elif 0 < n_rest < target:                             # мало -> досэмплить (редкий случай)
        keep = np.concatenate([rest_pos, rng.choice(rest_pos, target - n_rest, replace=True)])
    else:
        return X, y, groups, F
    idx = np.concatenate([other, keep])
    rng.shuffle(idx)
    return take(idx)


def _load_rep_cache():
    """Кеш числа повторов. Формат: {файл: {"n": 45, "src": "marker"|"manual"}}.

    Старый формат {файл: 45} тоже читается, но помечается src="legacy" и НЕ считается
    известным числом: в нём не сохранилось, откуда взялось значение.
    """
    if not os.path.exists(REP_COUNTS_PATH):
        return {}
    with open(REP_COUNTS_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for k, v in raw.items():
        out[k] = dict(v) if isinstance(v, dict) else {"n": int(v), "src": "legacy"}
    return out


def gather_rep_counts(sessions, raw_dir, cfg, ask=True, file_counts=None):
    """Собрать число повторов на каждый файл движения. Кеш в data/rep_counts.json.

    По счёту размечаются ТОЛЬКО файлы, где число реально известно:
      1) маркер в имени файла '_x45' (src="marker");
      2) введённое вручную число (src="manual").
    Авто-оценка — только подсказка при вводе, в разметку она не идёт: она подгоняется
    под диапазон rep_target_lo..hi и для файла с другим числом повторов даст число из
    этого диапазона, а не настоящее. Все остальные файлы (в т.ч. записи со старым
    форматом кеша, src="legacy") размечаются порогом активности.
    Возврат: {имя_файла: n_reps} — только известные числа.
    """
    cache = _load_rep_cache()
    if file_counts:                       # маркеры из имён файлов — высший приоритет
        cache.update({str(k): {"n": int(v), "src": "marker"} for k, v in file_counts.items()})

    files = [(key, cls, f) for key, info in sorted(sessions.items())
             for cls, f in info["files"].items() if cls in MOVES]
    known = {"marker", "manual", "threshold"}
    new_files = [t for t in files if cache.get(str(t[2]), {}).get("src") not in known]
    if ask and new_files:
        print("\n=== Число повторов по файлам (Enter/skip = размечать порогом, не по счёту) ===")
        for key, cls, f in new_files:
            rec = trim_recording(parse_txt(os.path.join(raw_dir, str(f)),
                                           n_emg=cfg.n_emg, n_gyro=cfg.n_gyro), cfg.trim_sec)
            emg_f = notch(bandpass(rec.emg, rec.fs, cfg.band_low, cfg.band_high, cfg.filter_order),
                          rec.fs, cfg.notch_freq, cfg.notch_q)[:, :cfg.n_emg]
            tgt = (cfg.rep_target_lo, cfg.rep_target_hi) if cfg.rep_target_hi > 0 else None
            auto = estimate_rep_count(emg_f, int(rec.fs), smooth_ms=cfg.rep_smooth_ms,
                                      min_gap_ms=cfg.rep_min_gap_ms, prominence=cfg.rep_prominence,
                                      target=tgt)
            try:
                ans = input(f"  {f} ({key} {cls}): подсказка ~{auto} "
                            f"(подогнана под {cfg.rep_target_lo}-{cfg.rep_target_hi}, "
                            f"не истина). Сколько было повторов? [Enter=порог] > ").strip()
            except EOFError:
                ans = ""
            if ans.isdigit() and int(ans) > 0:
                cache[str(f)] = {"n": int(ans), "src": "manual"}
            else:
                cache[str(f)] = {"n": 0, "src": "threshold"}   # размечаем порогом
        os.makedirs("data", exist_ok=True)
        with open(REP_COUNTS_PATH, "w", encoding="utf-8") as fh:
            json.dump(cache, fh, ensure_ascii=False, indent=2)
        print(f"  сохранено в {REP_COUNTS_PATH}")

    counts = {k: v["n"] for k, v in cache.items()
              if v.get("src") in ("marker", "manual") and int(v.get("n", 0)) > 0}
    n_thr = len(files) - sum(1 for _, _, f in files if str(f) in counts)
    print(f"  разметка: по счёту {len(files) - n_thr} файлов (маркер/вручную), "
          f"порогом {n_thr}")
    return counts


def _class_weights(y, nc, rest_idx, rest_mult):
    """Веса классов (обратная частота) с усиленным rest — чтобы покой ловился надёжнее."""
    w = compute_class_weights(y, nc)
    w[rest_idx] = w[rest_idx] * rest_mult
    return w


def _combine(move_dss, rest_ds, rest_idx, rest_ratio=1.5):
    """Собрать обучающую выборку: движения + общий rest, с балансировкой покоя.
    Возврат (X, y, groups): groups = ИНДЕКС СЕССИИ на окно — чтобы делить train/val по
    сессиям, а не случайно (иначе перекрытые на 75% окна текут между train и val = leakage)."""
    Xs, ys, gs, Fs = [], [], [], []
    for g, d in enumerate(move_dss):                      # каждая сессия движений — своя группа
        Xs.append(d.X); ys.append(d.y); gs.append(np.full(len(d.y), g, dtype=np.int64))
        Fs.append(d.F)
    if rest_ds is not None:                               # rest бьём на блоки-группы (тоже не течёт)
        base = len(move_dss)
        nchunks = max(1, len(move_dss))
        rg = base + (np.arange(len(rest_ds.y)) * nchunks) // max(1, len(rest_ds.y))
        Xs.append(rest_ds.X); ys.append(rest_ds.y); gs.append(rg.astype(np.int64))
        Fs.append(rest_ds.F)
    X, y, groups = np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)
    F = np.concatenate(Fs) if all(f is not None for f in Fs) else None
    return _balance_rest(X, y, groups, F, rest_idx, rest_ratio)


def _group_val_split(y, groups, frac=0.2, seed=42):
    """train/val с делением ПО ГРУППАМ (сессиям): окна одной сессии целиком в train ИЛИ val —
    устраняет утечку от перекрытия окон. Фолбэк на стратифицированный сплит, если групп < 3."""
    from sklearn.model_selection import GroupShuffleSplit
    if len(np.unique(groups)) < 3:
        return train_test_split(np.arange(len(y)), test_size=frac, stratify=y, random_state=seed)
    it, iv = next(GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
                  .split(np.arange(len(y)), y, groups))
    return it, iv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=os.path.expanduser("~/Downloads"))
    ap.add_argument("--out", default="data/models/cnn_transformer.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--device", default=None, help="cuda | cpu | mps (по умолч. авто)")
    ap.add_argument("--no-loso", action="store_true", help="пропустить честную оценку")
    ap.add_argument("--no-curve", action="store_true", help="пропустить кривую обучения (тяжёлая/хрупкая)")
    ap.add_argument("--eval-epochs", type=int, default=35, help="эпох на фолд в LOSO/кривой")
    ap.add_argument("--rest-weight", type=float, default=1.0,
                    help="множитель веса класса rest в лоссе (>1 = сильнее ловим покой, <1 = меньше)")
    ap.add_argument("--rest-ratio", type=float, default=1.5,
                    help="сколько rest относительно медианы движений (меньше = меньше покоя)")
    ap.add_argument("--no-augment", action="store_true", help="выключить аугментацию при обучении")
    ap.add_argument("--no-ask", action="store_true",
                    help="не спрашивать число повторов (взять из кеша rep_counts.json / порог)")
    ap.add_argument("--norm", choices=["zscore", "robust"], default="zscore",
                    help="нормировка EMG: zscore (по-канальная) | robust (сохраняет соотношение амплитуд)")
    ap.add_argument("--band-low", type=float, default=None,
                    help="нижняя граница полосы EMG, Гц (по умолч. из config)")
    ap.add_argument("--band-high", type=float, default=None,
                    help="верхняя граница полосы EMG, Гц; 0 = не резать сверху (highpass до Найквиста)")
    ap.add_argument("--no-low", action="store_true",
                    help="не добавлять отдельный низкочастотный блок 0.5-5 Гц")
    ap.add_argument("--clean", action="store_true",
                    help="чистить окна движений по распайке (выкид, где горит не та мышца)")
    ap.add_argument("--sessions", default=None,
                    help="фильтр номеров сессий: '14-18' (диапазон) или '14,15,18' (список)")
    ap.add_argument("--rep-smooth-ms", type=float, default=None, help="сглаживание огибающей для детекции повторов")
    ap.add_argument("--rep-min-gap-ms", type=float, default=None, help="мин. зазор между повторами, мс")
    ap.add_argument("--rep-prominence", type=float, default=None, help="порог выраженности пика (доля диапазона)")
    ap.add_argument("--mute-emg", default=None,
                    help="заглушить каналы EMG (1-индекс, напр. '1,2' = грудные) — исключить из нормировки и обнулить")
    ap.add_argument("--rep-target", default=None,
                    help="ожидаемый диапазон повторов/файл '40-50' (авто-подстройка зазора); '0' = выкл")
    args = ap.parse_args()

    seed_everything(42)
    cfg = Config()
    cfg.task = "movement_side"   # классы вида curl_right / lateral_left ...
    cfg.norm = args.norm
    if args.band_low is not None:
        cfg.band_low = args.band_low
    if args.band_high is not None:
        cfg.band_high = args.band_high
    if args.no_low:
        cfg.use_low = False
    cfg.max_epochs = args.epochs
    for a, c in [("rep_smooth_ms", "rep_smooth_ms"), ("rep_min_gap_ms", "rep_min_gap_ms"),
                 ("rep_prominence", "rep_prominence")]:
        if getattr(args, a) is not None:
            setattr(cfg, c, getattr(args, a))
    if args.mute_emg:
        cfg.mute_emg = tuple(int(c) - 1 for c in args.mute_emg.split(","))   # 1-индекс -> 0-индекс
    if args.rep_target is not None:
        if "-" in args.rep_target:
            lo, hi = args.rep_target.split("-")
            cfg.rep_target_lo, cfg.rep_target_hi = int(lo), int(hi)
        else:
            cfg.rep_target_hi = int(args.rep_target)   # '0' -> выкл авто
    if args.device:
        cfg.device = args.device
    dev = pick_device(cfg.device)

    sessions, file_counts = discover(args.raw_dir)
    if args.sessions:
        keep = _parse_sessions(args.sessions)
        sessions = {k: v for k, v in sessions.items()
                    if int(re.sub(r"\D", "", k) or 0) in keep}
        print(f"Фильтр сессий {sorted(keep)} -> оставлено {len(sessions)}")
    print(f"Найдено сессий: {sorted(sessions)}")
    for s, info in sorted(sessions.items()):
        print(f"  {s} ({info['side']}): " + ", ".join(info["files"]))
    mans, rest_man = make_manifests(sessions, args.raw_dir)
    if not mans:
        print("Не нашёл файлов движений. Проверь имена (curl/lateral/press...).")
        return

    rep_counts = gather_rep_counts(sessions, args.raw_dir, cfg, ask=not args.no_ask,
                                   file_counts=file_counts)

    all_labels = sorted({f"{cls}_{info['side']}" for info in sessions.values()
                         for cls in info["files"] if cls in MOVES}) + ["rest"]
    rest_idx = all_labels.index("rest")
    # движения — по сессиям (только активные окна); rest — ОТДЕЛЬНЫЙ ОБЩИЙ набор
    # (не привязан к сессиям): все rest-файлы в один датасет, добавляется в каждый фолд.
    # rest_from_quiet=True: тихие окна ВНУТРИ файлов движений (пауза после каждого повтора)
    # тоже идут в rest — покоя становится много и он «настоящий» из тех же сессий.
    DS = {s: build_dataset(c, args.raw_dir, cfg, label_names=all_labels,
                           active_only=True, rest_from_quiet=True, active_calib="file",
                           rep_counts=rep_counts, clean_pinout=args.clean)
          for s, c in mans.items()}
    rest_ds = build_dataset(rest_man, args.raw_dir, cfg, label_names=all_labels) if rest_man else None
    names = all_labels
    print(f"\nКлассы: {names}")
    for s in sorted(DS):
        print(f"  сессия {s} (движения): " + str(dict(zip(names, np.bincount(DS[s].y, minlength=len(names)).tolist()))))
    print(f"  rest (общий набор): {len(rest_ds.y) if rest_ds is not None else 0} окон из rest-файлов "
          f"(+ тихие окна из движений) · баланс rest ×{args.rest_ratio} медианы движений · вес ×{args.rest_weight}")

    loso_res, curve, cm = {}, {}, None
    if len(DS) >= 2 and not args.no_loso:
        from torch.utils.data import DataLoader
        from utils.metrics import confusion
        from utils.evaluate import learning_curve, movement_only
        cfg.max_epochs = args.eval_epochs
        nmov = len([n for n in names if n != "rest"])
        print(f"\n=== Честная оценка (LOSO, movement-only, {args.eval_epochs} эпох/фолд) ===")
        cm = np.zeros((len(names), len(names)), dtype=int)
        for test_s in sorted(DS):
            tr = [DS[s] for s in DS if s != test_s]
            Xtr, ytr, gtr, Ftr = _combine(tr, rest_ds, rest_idx, args.rest_ratio)   # + признаки
            it, iv = _group_val_split(ytr, gtr, frac=0.2)   # val = отдельные сессии (без утечки)
            m = CNNTransformer(cfg.n_channels, len(names), cfg)
            fit = Ftr[it] if Ftr is not None else None
            fiv = Ftr[iv] if Ftr is not None else None
            res = train_model(m, EMGWindowDataset(Xtr[it], ytr[it], augment=not args.no_augment, F=fit),
                              EMGWindowDataset(Xtr[iv], ytr[iv], F=fiv), cfg,
                              class_weights=_class_weights(ytr, len(names), rest_idx, args.rest_weight),
                              verbose=False)
            met, yt, yp = movement_only(res["model"],
                                        EMGWindowDataset(DS[test_s].X, DS[test_s].y, F=DS[test_s].F),
                                        names, device=dev)
            loso_res[str(test_s)] = met
            cm += confusion(yt, yp, len(names))
            # полная оценка со ВСЕМИ классами (включая rest) на тестовой сессии
            import torch as _t
            with _t.no_grad():
                _ff = (_t.from_numpy(DS[test_s].F).float().to(dev)
                       if DS[test_s].F is not None else None)
                fp = res["model"](_t.from_numpy(DS[test_s].X).float().to(dev), _ff).argmax(1).cpu().numpy()
            full_acc = float((fp == DS[test_s].y).mean())
            met["full_acc"] = full_acc
            print(f"  тест на сессии {test_s}: move-acc={met['accuracy']:.3f} f1={met['f1_macro']:.3f} | полная(с rest)={full_acc:.3f}")
        print(f"  СРЕДНЕЕ movement-only={np.mean([m['accuracy'] for m in loso_res.values()]):.3f} "
              f"(случайно={1/nmov:.2f}) | полная(с rest)={np.mean([m['full_acc'] for m in loso_res.values()]):.3f}")
        cm = cm.tolist()   # матрица готова СРАЗУ после LOSO — не теряем её, если кривая упадёт
        if not args.no_curve:
            print("Кривая обучения (точность vs число обучающих сессий)...")
            S = len(DS)
            ks = sorted({1, max(1, S // 4), max(1, S // 2), max(1, 3 * S // 4), S - 1})
            try:
                curve = {str(k): v for k, v in learning_curve(DS, cfg, epochs=args.eval_epochs, ks=ks).items()}
            except Exception as e:
                print(f"  кривая обучения пропущена (ошибка/память): {e}")
                curve = {}
        cfg.max_epochs = args.epochs

    # финальная модель на ВСЕХ движениях + общий rest -> чекпойнт
    print("\n=== Обучаю финальную модель ===")
    X, y, groups, F = _combine([DS[s] for s in DS], rest_ds, rest_idx, args.rest_ratio)
    it, iv = _group_val_split(y, groups, frac=0.2)   # val = отдельные сессии (без утечки окон)
    model = CNNTransformer(cfg.n_channels, len(names), cfg)
    Fit = F[it] if F is not None else None
    Fiv = F[iv] if F is not None else None
    res = train_model(model, EMGWindowDataset(X[it], y[it], augment=not args.no_augment, F=Fit),
                      EMGWindowDataset(X[iv], y[iv], F=Fiv), cfg,
                      class_weights=_class_weights(y, len(names), rest_idx, args.rest_weight), verbose=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_checkpoint(res["model"], cfg, names, args.out,
                    history=res["history"], best_f1=res["best_f1"],
                    loso=loso_res, learning_curve=curve, confusion=cm)
    print(f"\nГотово. Чекпойнт: {args.out}  (val-F1={res['best_f1']:.3f})")
    print("LOSO и кривая обучения сохранены В чекпойнт — их видно в 04-м ноутбуке без переобучения.")


if __name__ == "__main__":
    main()
