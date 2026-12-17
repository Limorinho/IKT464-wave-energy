"""In-situ wave buoy observations (Statens vegvesen E39 buoys on MET Norway THREDDS).

Records are 10-minute spectral estimates time-stamped at the END of the
sampling period. Directions are "coming from" (NORA3 uses "going to").
"""

import logging

import numpy as np
import pandas as pd
import xarray as xr

log = logging.getLogger(__name__)

WAVE_VARS = ["Hm0", "Tm01", "Tm02", "Tp", "Mdir", "Hm0a", "Hm0b"]


def fetch_months(url_template: str, dates: pd.DatetimeIndex, variables=WAVE_VARS) -> pd.DataFrame:
    """10-minute records for every month touched by `dates`."""
    months = sorted({d.replace(day=1) for d in dates})
    parts = []
    for m in months:
        url = url_template.format(date=m)
        with xr.open_dataset(url) as ds:
            df = ds[variables + ["latitude", "longitude"]].to_dataframe()
            df.attrs["history"] = ds.attrs.get("history", "")
        parts.append(df)
        log.info("Buoy %s: %d records", url.rsplit("/", 1)[-1], len(df))
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    return df.loc[dates[0]: dates[-1] + pd.Timedelta(days=1)]


def circular_mean_deg(x) -> float:
    x = np.radians(np.asarray(x, dtype=float))
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan
    return float(np.degrees(np.arctan2(np.sin(x).mean(), np.cos(x).mean())) % 360)


def to_hourly(df: pd.DataFrame, min_records: int = 4) -> pd.DataFrame:
    """Average 10-min records centred on each full hour, to match NORA3's
    instantaneous hourly fields. A record ending at t covers [t-10min, t], so
    records ending in (H-30min, H+30min] are assigned to hour H. Hours with
    fewer than `min_records` of the 6 possible records are dropped.
    """
    shifted = df.copy()
    shifted.index = shifted.index - pd.Timedelta(minutes=5)  # centre of each record
    hour = shifted.index.round("h")
    scalar = [c for c in shifted.columns if c not in ("Mdir", "latitude", "longitude")]
    g = shifted.groupby(hour)
    out = g[scalar].mean()
    if "Mdir" in shifted:
        out["Mdir"] = g["Mdir"].agg(circular_mean_deg)
    out["n_records"] = g["Hm0"].count()
    out = out[out["n_records"] >= min_records]
    out.index.name = "time"
    return out
