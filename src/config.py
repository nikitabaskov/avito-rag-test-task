"""Загрузка configs/default.yaml в dict."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = _ROOT / "configs" / "default.yaml"


def resolve_device(device: str | None) -> str | None:
    """CPU-фолбэк. `cuda` при недоступной cuda → `cpu`; `auto`/None → cuda если есть,
    иначе cpu. Явный `cpu`/`mps`/... возвращается как есть. Torch-импорт ленивый и
    отказоустойчивый (нет torch → cpu), чтобы конфиг грузился без ML-стека."""
    if device not in (None, "auto", "cuda"):
        return device
    try:
        import torch

        cuda = torch.cuda.is_available()
    except Exception:
        cuda = False
    if device in (None, "auto"):
        return "cuda" if cuda else "cpu"
    return "cuda" if cuda else "cpu"  # device == "cuda"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Прочитать YAML-конфиг. Пути в конфиге — относительно корня репозитория.

    Поля `dense.device` / `rerank.device` резолвятся через `resolve_device`
    (авто-фолбэк на cpu, если cuda недоступна) — не меняет вывод на GPU-машине."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for sect in ("dense", "rerank"):
        s = cfg.get(sect)
        if isinstance(s, dict) and "device" in s:
            s["device"] = resolve_device(s["device"])
    return cfg
