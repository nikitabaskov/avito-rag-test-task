"""Загрузка configs/default.yaml в dict."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = _ROOT / "configs" / "default.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    """Прочитать YAML-конфиг. Пути в конфиге — относительно корня репозитория."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)
