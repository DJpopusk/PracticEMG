"""Цикл обучения и оценки: AdamW + CrossEntropy, отбор best_state по val-F1.

Также содержит утилиты воспроизводимости и честного разбиения по испытуемым
(GroupKFold / leave-subject-out), как в курсовой.
"""
from __future__ import annotations

import copy
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold, StratifiedKFold

from config import Config
from utils.dataset import EMGWindowDataset
from utils.metrics import compute_metrics


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(pref: str) -> torch.device:
    if pref == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if pref == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device
             ) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for xb, fb, yb in loader:
        logits = model(xb.to(device), fb.to(device) if fb.numel() else None)
        ps.append(logits.argmax(1).cpu().numpy())
        ys.append(yb.numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(ps)
    return compute_metrics(y_true, y_pred), y_true, y_pred


def train_model(
    model: nn.Module,
    train_ds: EMGWindowDataset,
    val_ds: EMGWindowDataset,
    cfg: Config,
    class_weights: Optional[torch.Tensor] = None,
    verbose: bool = True,
) -> Dict:
    """Обучить модель, вернуть лучшие веса и историю метрик."""
    device = pick_device(cfg.device)
    model.to(device)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)

    cw = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(weight=cw)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_state = copy.deepcopy(model.state_dict())
    best_f1, best_epoch, no_improve = -1.0, 0, 0
    history: List[Dict] = []

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running = 0.0
        for xb, fb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            fb = fb.to(device) if fb.numel() else None
            opt.zero_grad()
            loss = criterion(model(xb, fb), yb)
            loss.backward()
            opt.step()
            running += loss.item() * xb.size(0)
        train_loss = running / len(train_ds)

        val_metrics, _, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"эпоха {epoch:3d} | loss {train_loss:.4f} | "
                  f"val acc {val_metrics['accuracy']:.3f} f1 {val_metrics['f1_macro']:.3f}")

        if no_improve >= cfg.patience:
            if verbose:
                print(f"ранняя остановка на эпохе {epoch} (лучшая — {best_epoch})")
            break

    model.load_state_dict(best_state)
    return {"model": model, "best_state": best_state,
            "best_f1": best_f1, "best_epoch": best_epoch, "history": history}


def compute_class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    """Обратно-частотные веса классов для несбалансированных данных."""
    counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (n_classes * counts)
    return torch.tensor(w, dtype=torch.float32)


def make_splits(y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 42):
    """Разбиение на фолды.

    Если испытуемых >= n_splits — честный GroupKFold (leave-subjects-out).
    Иначе (данные одного человека) — стратифицированный по классам KFold.
    Возвращает список (train_idx, val_idx).
    """
    n_subjects = len(np.unique(groups))
    if n_subjects >= n_splits:
        gkf = GroupKFold(n_splits=n_splits)
        return list(gkf.split(np.zeros(len(y)), y, groups))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))
