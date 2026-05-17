"""Download NHAMCS ED Stata public-use files from the CDC.

Direct, known-good URLs as of mid-2026. NHAMCS data collection ended in
2022; years 2019-2022 are the most recent four.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.utils import setup_logging  # noqa: E402

log = setup_logging()

BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/stata"
HEADERS = {"User-Agent": "Mozilla/5.0 (triagegeist)"}


def url_for(year: int) -> str:
    return f"{BASE}/ed{year}-stata.zip"


def download(url: str, dest: Path) -> bool:
    log.info("GET %s", url)
    try:
        with requests.get(url, stream=True, timeout=180, headers=HEADERS) as r:
            if r.status_code != 200:
                log.warning("  -> HTTP %s", r.status_code)
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    f.write(chunk)
        log.info("  -> %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
        return True
    except requests.RequestException as e:
        log.warning("  -> %s", e)
        return False


def extract_dta(zip_path: Path, target_dir: Path, year: int) -> Path | None:
    try:
        with zipfile.ZipFile(zip_path) as z:
            dtas = [n for n in z.namelist() if n.lower().endswith(".dta")]
            if not dtas:
                log.warning("No .dta inside %s; contents: %s", zip_path.name, z.namelist())
                return None
            z.extract(dtas[0], target_dir)
            inner = target_dir / dtas[0]
            final = target_dir / f"ed{year}.dta"
            if final.exists():
                final.unlink()
            inner.rename(final)
            log.info("Extracted -> %s", final.name)
            return final
    except zipfile.BadZipFile as e:
        log.warning("Bad zip: %s (%s)", zip_path.name, e)
        return None


def fetch_year(year: int) -> bool:
    final = config.RAW_DIR / f"ed{year}.dta"
    if final.exists():
        log.info("Year %d already present — skip", year)
        return True

    tmp = config.RAW_DIR / f"_nhamcs_{year}.zip"
    if not download(url_for(year), tmp):
        return False
    out = extract_dta(tmp, config.RAW_DIR, year)
    tmp.unlink(missing_ok=True)
    return out is not None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", nargs="+", type=int, default=[2019, 2020, 2021, 2022])
    args = ap.parse_args()

    results = {y: fetch_year(y) for y in args.years}
    log.info("Summary: %s", results)
    if not all(results.values()):
        sys.exit(1)
    log.info("All years downloaded.")


if __name__ == "__main__":
    main()