"""Сохранение/загрузка обученной модели вместе с конфигом и именами классов."""
from __future__ import annotations

from dataclasses import asdict
from typing import List, Optional, Tuple

import torch

from config import Config
from models import CNNTransformer


def save_checkpoint(model: torch.nn.Module, cfg: Config, label_names: List[str], path: str,
                    history: Optional[list] = None, best_f1: Optional[float] = None,
                    loso: Optional[dict] = None, learning_curve: Optional[dict] = None,
                    confusion: Optional[list] = None) -> None:
    torch.save({
        "state_dict": model.state_dict(),
        "label_names": list(label_names),
        "cfg": asdict(cfg),
        "history": history or [],       # [{epoch, train_loss, accuracy, f1_macro}, ...]
        "best_f1": best_f1,
        "loso": loso or {},             # {сессия: {"accuracy":.., "f1_macro":..}}
        "learning_curve": learning_curve or {},   # {n_обучающих_сессий: точность}
        "confusion": confusion or [],   # суммарная матрица ошибок LOSO (список списков)
    }, path)


def load_history(path: str) -> Tuple[list, Optional[float]]:
    """Прочитать историю обучения и best-F1 из чекпойнта (без загрузки модели)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt.get("history", []), ckpt.get("best_f1", None)


def load_eval(path: str) -> dict:
    """Достать из чекпойнта всё для графиков: история, LOSO, кривая обучения, матрица, классы."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return {
        "history": ckpt.get("history", []),
        "best_f1": ckpt.get("best_f1", None),
        # "lobo" — имя поля в чекпойнтах, сохранённых до переименования метода в LOSO
        "loso": ckpt.get("loso") or ckpt.get("lobo", {}),
        "learning_curve": ckpt.get("learning_curve", {}),
        "confusion": ckpt.get("confusion", []),
        "label_names": ckpt.get("label_names", []),
    }


def load_checkpoint(path: str, device: str = "cpu") -> Tuple[CNNTransformer, Config, List[str]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = Config(**ckpt["cfg"])
    names = ckpt["label_names"]
    model = CNNTransformer(cfg.n_channels, len(names), cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, cfg, names
