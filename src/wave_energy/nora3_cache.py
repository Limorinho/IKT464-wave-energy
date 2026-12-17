"""Local cache of hourly NORA3 values at the dataset's label cells.

The patch centres of every region are fixed, so their NORA3 cells can be
fetched once per day for the whole period and reused by the dataset build
(labels) and the time-series analysis. Each day and region is ONE OPeNDAP
ASCII request with all variables over a small index box, which keeps the load
on thredds.met.no low (it rate-limits clients with HTTP 429).

Cache layout (data/raw/nora3_cells/):
  cells.parquet        region, patch_id, lat, lon, rlat_idx, rlon_idx, cell_dist_km, model_depth
  <YYYY-MM>.parquet    time, region, patch_id, <variables>
"""

import functools
import logging
import re
import time

import numpy as np
import pandas as pd
import requests

from . import nora3
from .config import DATA_RAW
from .regions import region_geometry

log = logging.getLogger(__name__)

CACHE = DATA_RAW / "nora3_cells"
CELL_VARS = ["hs", "tmp", "tp", "tm1", "tm2", "thq", "Pdir", "hs_sea", "hs_swell", "tp_swell", "thq_swell", "ff", "dd"]
FILL_LIMIT = 1e6  # NORA3 _FillValue is -9999999


def label_cells(cfg: dict) -> pd.DataFrame:
    """Nearest sea cell for every patch centre of every region (cached)."""
    path = CACHE / "cells.parquet"
    if path.exists():
        return pd.read_parquet(path)
    template = cfg["nora3"]["url_template"]
    grid = nora3.load_grid(template, pd.Timestamp(cfg["dataset"]["start"]))
    sea = np.isfinite(grid.model_depth.values) & (grid.model_depth.values > 0)
    rows = []
    for region_name, region in cfg["regions"].items():
        _, _, _, latlons = region_geometry(region, cfg["dataset"])
        for k, (lat, lon) in enumerate(latlons):
            d = np.where(sea, nora3.haversine_km(lat, lon, grid.latitude.values, grid.longitude.values), np.inf)
            i, j = np.unravel_index(np.argmin(d), d.shape)
            rows.append({"region": region_name, "patch_id": k, "lat": lat, "lon": lon, "rlat_idx": int(i),
                         "rlon_idx": int(j), "cell_dist_km": float(d[i, j]),
                         "model_depth": float(grid.model_depth.values[i, j])})
    df = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def parse_dap_ascii(text: str) -> dict:
    """Arrays from a DAP2 .ascii response: {name: ndarray}, Grid arrays keyed by variable name."""
    out = {}
    lines = text.split("\n")
    k = lines.index("-" * 45) + 1 if "-" * 45 in lines else 0
    while k < len(lines):
        m = re.match(r"^(?:(\w+)\.)?(\w+)((?:\[\d+\])+)$", lines[k].strip())
        if not m:
            k += 1
            continue
        parent, name, dims = m.groups()
        shape = tuple(int(x) for x in re.findall(r"\[(\d+)\]", dims))
        k += 1
        values = []
        while k < len(lines) and lines[k].strip():
            row = lines[k].strip()
            if row.startswith("["):
                row = row.split(",", 1)[1]
            values += [float(v) for v in row.split(",") if v.strip()]
            k += 1
        if parent is None or parent == name:  # skip the Grid map copies (hs.time, hs.rlat, ...)
            out[name] = np.array(values).reshape(shape)
    return out


def fetch_region_day(template: str, day: pd.Timestamp, box: tuple, variables=CELL_VARS, pause: float = 0.5) -> dict:
    """One request: all `variables` for one day over the index box (r0, r1, c0, c1), inclusive."""
    r0, r1, c0, c1 = box
    url = nora3.day_url(template, day) + ".ascii"
    hyper = f"[0:1:23][{r0}:1:{r1}][{c0}:1:{c1}]"
    query = ",".join(f"{v}{hyper}" for v in variables) + ",time"
    for attempt in range(7):
        try:
            r = requests.get(f"{url}?{query}", timeout=120)
            if r.status_code == 200 and "Dataset {" in r.text:
                out = parse_dap_ascii(r.text)
                # Under load the server can return a truncated body: accept only complete responses
                if all(v in out and out[v].shape == out[variables[0]].shape for v in variables) and "time" in out:
                    time.sleep(pause)
                    return out
                status, wait = "200 but incomplete body", 0
            else:
                status = r.status_code
                wait = int(r.headers.get("Retry-After", 0) or 0)
        except requests.RequestException as exc:
            status, wait = repr(exc)[:60], 0
        wait = wait or min(30 * 2**attempt, 600)
        log.warning("NORA3 %s: HTTP %s, retry %d in %d s", f"{day:%Y-%m-%d}", status, attempt + 1, wait)
        time.sleep(wait)
    raise RuntimeError(f"NORA3 fetch failed for {day:%Y-%m-%d} box {box}")


def fetch_month(cfg: dict, month: pd.Timestamp) -> pd.DataFrame:
    """Hourly values at all label cells for one month (one request per region and day)."""
    cells = label_cells(cfg)
    template = cfg["nora3"]["url_template"]
    parts = []
    for day in pd.date_range(month, month + pd.offsets.MonthEnd(0), freq="D"):
        for region_name, c in cells.groupby("region"):
            box = (c.rlat_idx.min(), c.rlat_idx.max(), c.rlon_idx.min(), c.rlon_idx.max())
            arr = fetch_region_day(template, day, box)
            times = pd.to_datetime(arr["time"], unit="s")
            for row in c.itertuples():
                i, j = row.rlat_idx - box[0], row.rlon_idx - box[2]
                df = pd.DataFrame({v: arr[v][:, i, j] for v in CELL_VARS})
                df = df.where(df.abs() < FILL_LIMIT)
                df.insert(0, "time", times)
                df.insert(1, "region", region_name)
                df.insert(2, "patch_id", row.patch_id)
                parts.append(df)
    return pd.concat(parts, ignore_index=True)


def month_path(month: pd.Timestamp):
    return CACHE / f"{month:%Y-%m}.parquet"


@functools.lru_cache(maxsize=8)
def _load_month(key: str) -> pd.DataFrame:
    path = CACHE / f"{key}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path).set_index(["region", "time", "patch_id"]).sort_index()


DIRECTION_VARS = {"thq", "Pdir", "dd", "thq_sea", "thq_swell"}


def labels_at(cfg: dict, region_name: str, t: pd.Timestamp, variables=CELL_VARS) -> pd.DataFrame:
    """Same output as nora3.fetch_points_at, from the cache: one row per patch, linearly
    interpolated between the bracketing hours (circular for directions).
    Raises FileNotFoundError if a needed month is not cached."""
    t0 = t.floor("h")
    t1 = t0 + pd.Timedelta(hours=1)
    w = (t - t0) / pd.Timedelta(hours=1)
    cells = label_cells(cfg)
    cells = cells[cells.region == region_name].sort_values("patch_id")
    a = _load_month(f"{t0:%Y-%m}").loc[(region_name, t0)]
    b = _load_month(f"{t1:%Y-%m}").loc[(region_name, t1)] if w > 0 else a
    rows = []
    for c in cells.itertuples():
        r = {"lat": c.lat, "lon": c.lon, "cell_dist_km": c.cell_dist_km, "model_depth": c.model_depth}
        for v in variables:
            x0, x1 = float(a.loc[c.patch_id, v]), float(b.loc[c.patch_id, v])
            r[v] = float((x0 + w * ((x1 - x0 + 180) % 360 - 180)) % 360) if v in DIRECTION_VARS else (1 - w) * x0 + w * x1
        rows.append(r)
    df = pd.DataFrame(rows)
    df.attrs.update({"t0": str(t0), "t1": str(t1), "weight": float(w)})
    return df
