"""NORA3 wave hindcast (MET Norway WINDSURFER/MyWaveWAM 3 km) access over OPeNDAP.

Data are read one daily file at a time and subset on the server side, so only
the requested grid point(s) are transferred.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .config import DATA_RAW

log = logging.getLogger(__name__)

GRID_FILE = DATA_RAW / "nora3_grid.nc"


def day_url(template: str, date: pd.Timestamp) -> str:
    return template.format(date=date)


def load_grid(template: str, ref_date: pd.Timestamp, path: Path = GRID_FILE) -> xr.Dataset:
    """2-D latitude, longitude and model_depth on the rotated grid (cached locally)."""
    if path.exists():
        return xr.open_dataset(path)
    log.info("Downloading NORA3 grid definition to %s", path)
    with xr.open_dataset(day_url(template, ref_date)) as ds:
        grid = ds[["latitude", "longitude", "model_depth"]].load()
    grid.encoding.pop("unlimited_dims", None)
    grid.attrs["source"] = day_url(template, ref_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    grid.to_netcdf(path)
    return grid


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def nearest_sea_point(grid: xr.Dataset, lat: float, lon: float) -> dict:
    """Index of the closest grid cell with a valid (sea) model depth."""
    dist = haversine_km(lat, lon, grid.latitude.values, grid.longitude.values)
    dist = np.where(np.isfinite(grid.model_depth.values) & (grid.model_depth.values > 0), dist, np.inf)
    i, j = np.unravel_index(np.argmin(dist), dist.shape)
    return {
        "rlat_idx": int(i),
        "rlon_idx": int(j),
        "grid_lat": float(grid.latitude.values[i, j]),
        "grid_lon": float(grid.longitude.values[i, j]),
        "model_depth_m": float(grid.model_depth.values[i, j]),
        "distance_km": float(dist[i, j]),
    }


def fetch_map(template: str, grid: xr.Dataset, time: pd.Timestamp, aoi, variables: list[str]) -> xr.Dataset:
    """Fields on the native grid for the hour nearest `time`, cropped to a lon/lat box."""
    lon_min, lat_min, lon_max, lat_max = aoi
    inside = (
        (grid.latitude >= lat_min) & (grid.latitude <= lat_max)
        & (grid.longitude >= lon_min) & (grid.longitude <= lon_max)
    ).values
    ii, jj = np.where(inside)
    sl = dict(rlat=slice(ii.min() - 1, ii.max() + 2), rlon=slice(jj.min() - 1, jj.max() + 2))
    with xr.open_dataset(day_url(template, time.normalize())) as ds:
        out = ds[variables + ["latitude", "longitude", "model_depth"]].isel(**sl).sel(time=time, method="nearest").load()
    out.attrs["requested_time"] = str(time)
    return out


DIRECTION_VARS = {"thq", "Pdir", "dd", "thq_sea", "thq_swell"}


def fetch_points_at(template: str, grid: xr.Dataset, time: pd.Timestamp, points: list[tuple[float, float]],
                    variables: list[str]) -> pd.DataFrame:
    """Values at the nearest sea cell to each (lat, lon), linearly interpolated
    in time between the two bracketing hourly fields (circular for directions).
    """
    t0 = time.floor("h")
    t1 = t0 + pd.Timedelta(hours=1)
    w = (time - t0) / pd.Timedelta(hours=1)
    sea = np.isfinite(grid.model_depth.values) & (grid.model_depth.values > 0)
    cells = []
    for lat, lon in points:
        d = np.where(sea, haversine_km(lat, lon, grid.latitude.values, grid.longitude.values), np.inf)
        cells.append(np.unravel_index(np.argmin(d), d.shape) + (float(d.min()),))
    ii = [c[0] for c in cells]
    jj = [c[1] for c in cells]
    sl = dict(rlat=slice(min(ii), max(ii) + 1), rlon=slice(min(jj), max(jj) + 1))

    def load(t, attempts=4):
        # THREDDS occasionally refuses to open a file; retry with backoff.
        for k in range(attempts):
            try:
                with xr.open_dataset(day_url(template, t.normalize())) as ds:
                    return ds[variables].isel(**sl).sel(time=t).load()
            except (OSError, KeyError, RuntimeError):
                if k == attempts - 1:
                    raise
                log.warning("NORA3 read failed for %s, retry %d", t, k + 1)
                time.sleep(10 * (k + 1))

    a = load(t0)
    b = load(t1) if w > 0 else a
    rows = []
    for (i, j, dist), (lat, lon) in zip(cells, points):
        r = {"lat": lat, "lon": lon, "cell_dist_km": dist,
             "model_depth": float(grid.model_depth.values[i, j])}
        for v in variables:
            x0 = float(a[v].values[i - sl["rlat"].start, j - sl["rlon"].start])
            x1 = float(b[v].values[i - sl["rlat"].start, j - sl["rlon"].start])
            if v in DIRECTION_VARS:
                r[v] = float((x0 + w * ((x1 - x0 + 180) % 360 - 180)) % 360)
            else:
                r[v] = (1 - w) * x0 + w * x1
        rows.append(r)
    df = pd.DataFrame(rows)
    df.attrs.update({"t0": str(t0), "t1": str(t1), "weight": float(w)})
    return df


def _fetch_point_day(url: str, i: int, j: int, variables: list[str]) -> xr.Dataset:
    with xr.open_dataset(url) as ds:
        return ds[variables].isel(rlat=i, rlon=j).load()


def fetch_point(
    template: str,
    dates: pd.DatetimeIndex,
    point: dict,
    variables: list[str],
    workers: int = 4,
) -> xr.Dataset:
    """Hourly time series at one grid point, concatenated over daily files.

    Days that fail to download are logged and skipped; the gap shows up as
    missing timestamps and is reported by the caller.
    """
    urls = [day_url(template, d) for d in dates]

    def job(url):
        try:
            return _fetch_point_day(url, point["rlat_idx"], point["rlon_idx"], variables)
        except Exception as exc:  # network / server errors on individual days
            log.warning("Failed %s: %s", url, exc)
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = [p for p in pool.map(job, urls) if p is not None]
    if not parts:
        raise RuntimeError("No NORA3 data could be retrieved")
    ds = xr.concat(parts, dim="time").sortby("time")
    ds = ds.drop_duplicates("time")
    ds.attrs.update({f"point_{k}": v for k, v in point.items()})
    ds.attrs["source_template"] = template
    ds.attrs["n_days_requested"] = len(urls)
    ds.attrs["n_days_retrieved"] = len(parts)
    return ds
