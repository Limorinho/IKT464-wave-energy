"""Project paths and study configuration."""

from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = ROOT / "config" / "sites.yaml"
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"


def load_config(path: Path = CONFIG_FILE) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def period_days(cfg: dict) -> pd.DatetimeIndex:
    """Daily dates (UTC, tz-naive) covering the configured period, inclusive."""
    return pd.date_range(cfg["period"]["start"], cfg["period"]["end"], freq="D")
