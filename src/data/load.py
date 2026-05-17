"""NHAMCS loaders.

NHAMCS public-use files ship in Stata `.dta` format with uppercase column
names. We read them with pyreadstat (faster + preserves value labels), keep
only the columns declared in `config.FEATURE_COLS + [TARGET]`, and stack
across years.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd
import pyreadstat

from src import config
from src.utils import setup_logging

log = setup_logging()


def load_nhamcs(path: Path) -> pd.DataFrame:
    """Read one NHAMCS Stata file. Adds a YEAR column inferred from the filename.

    Expected filename pattern: ``ed{YY}.dta`` or ``ED{YYYY}.dta``.
    """
    path = Path(path)
    df, _meta = pyreadstat.read_dta(str(path))
    df.columns = [c.upper() for c in df.columns]

    year = _infer_year(path.stem)
    df["YEAR"] = year

    wanted = [c for c in (config.FEATURE_COLS + [config.TARGET]) if c in df.columns]
    missing = set(config.FEATURE_COLS + [config.TARGET]) - set(wanted)
    if missing:
        log.warning("Year %s missing columns: %s", year, sorted(missing))
    return df[wanted].copy()


def stack_years(files: Iterable[Path]) -> pd.DataFrame:
    """Concatenate per-year NHAMCS frames into one panel."""
    frames = [load_nhamcs(f) for f in files]
    out = pd.concat(frames, ignore_index=True, sort=False)
    log.info("Stacked %d visits across %d files", len(out), len(frames))
    return out


def _infer_year(stem: str) -> int:
    digits = "".join(ch for ch in stem if ch.isdigit())
    if len(digits) == 2:
        n = int(digits)
        return 2000 + n if n < 50 else 1900 + n
    if len(digits) >= 4:
        return int(digits[:4])
    raise ValueError(f"Cannot infer year from filename stem '{stem}'")