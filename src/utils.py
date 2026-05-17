"""Generic helpers shared across modules."""
from __future__ import annotations

import json
import logging
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Idempotent logger configured for stdout."""
    logger = logging.getLogger("triagegeist")
    if logger.handlers:
        return logger
    logger.setLevel(level)
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(h)
    logger.propagate = False
    return logger


def seed_everything(seed: int) -> None:
    """Best-effort determinism across numpy / random / framework RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import lightgbm  # noqa: F401
    except ImportError:
        pass
    # LightGBM picks up `seed` from its params dict; no global setter.


def new_run_dir(base: Path, tag: str = "run") -> Path:
    """Timestamped run directory: runs/run-2026-05-16-1230/."""
    stamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    out = base / f"{tag}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)