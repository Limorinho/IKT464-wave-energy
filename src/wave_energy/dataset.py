"""Build a supervised dataset: Sentinel-1 patches paired with NORA3 labels.

One sample = (region, Sentinel-1 overpass, patch centre). For each sample:
  inputs  - VV and VH sigma0 [dB] (thermal noise removed, multilooked) and
            incidence angle [deg], a north-up (UTM grid north) square patch
  labels  - NORA3 wave/wind parameters at the nearest sea cell, interpolated
            linearly to the SAR time, plus theoretical wave power (finite depth)

Only the annotation XML is downloaded; image windows are read remotely from
the cloud-optimised GeoTIFFs (HTTP range requests), a few MB per scene.

Layout under data/processed/dataset_<name>/<region>/:
  <scene_tag>.npz      patches float16 [n, 3, H, W] (vv_db, vh_db, incidence)
  <scene_tag>.parquet  one row per patch (labels + metadata), incl. skipped ones
"""

import logging
import math

import numpy as np
import pandas as pd
from rasterio.transform import rowcol
from rasterio.warp import transform as warp_transform

from . import nora3, nora3_cache
from . import sentinel1 as s1
from .config import DATA_PROCESSED, DATA_RAW
from .regions import region_geometry, utm_epsg  # noqa: F401  (re-exported)
from .sar_compare import platform_heading, scene_time
from .wave_power import deep_water_power, finite_depth_power

log = logging.getLogger(__name__)

CHANNELS = ["vv_db", "vh_db", "incidence_deg"]
LABEL_VARS = ["hs", "tmp", "tp", "tm1", "tm2", "thq", "Pdir", "hs_sea", "hs_swell", "tp_swell", "thq_swell", "ff", "dd"]


def out_dir(ds_cfg: dict, region_name: str):
    return DATA_PROCESSED / f"dataset_{ds_cfg['name']}" / region_name


def build_scene(cfg: dict, region_name: str, scene: str, orbit_direction: str | None = None) -> pd.DataFrame:
    """Process one scene for one region; writes npz + parquet and returns the rows."""
    ds_cfg, c1 = cfg["dataset"], cfg["sentinel1"]
    region = cfg["regions"][region_name]
    t_sar = scene_time(scene)
    tag = f"{t_sar:%Y%m%dT%H%M%S}_{scene[:3]}"
    odir = out_dir(ds_cfg, region_name)
    odir.mkdir(parents=True, exist_ok=True)
    epsg, aoi, centres, latlons = region_geometry(region, ds_cfg)
    base = {"region": region_name, "scene": scene, "sar_time": t_sar, "orbit_direction": orbit_direction,
            "utm_epsg": epsg}

    pols = ds_cfg["pols"]
    files = s1.scene_files(c1, scene, DATA_RAW / "sentinel1" / scene, pols=pols, download_measurement=False)
    bands = [(files[p]["measurement"], files[p]["calibration"], files[p]["noise"]) for p in pols]
    try:
        sig, tr, crs, inc, info = s1.calibrated_crops(bands, files[pols[0]]["annotation"], aoi, dst_epsg=epsg,
                                                      res=ds_cfg["res_m"], gdal_env=s1.gdal_remote_env(files["token"]),
                                                      looks=ds_cfg.get("looks", 1))
    except ValueError as exc:  # AOI outside this scene's footprint
        rows = pd.DataFrame([{**base, "patch_id": k, "status": f"skipped: {exc}"} for k in range(len(centres))])
        rows.to_parquet(odir / f"{tag}.parquet")
        return rows
    heading = platform_heading(files[pols[0]]["annotation"])

    try:
        # Local cache first (scripts/nora3_timeseries.py): no THREDDS requests per scene
        labels = nora3_cache.labels_at(cfg, region_name, t_sar, LABEL_VARS)
    except FileNotFoundError:
        labels = nora3.fetch_points_at(cfg["nora3"]["url_template"],
                                       nora3.load_grid(cfg["nora3"]["url_template"], t_sar.normalize()),
                                       t_sar, latlons, LABEL_VARS)
    half = ds_cfg["patch_px"] // 2
    patches, rows = [], []
    for k, ((x, y), lab) in enumerate(zip(centres, labels.to_dict("records"))):
        r, c = rowcol(tr, x, y)
        win = (slice(r - half, r + half), slice(c - half, c + half))
        row = {**base, "patch_id": k, "centre_x": x, "centre_y": y, "heading_deg": heading,
               "noise_floored_frac_vv": info["floored_fraction"][0],
               "noise_floored_frac_vh": info["floored_fraction"][1] if len(pols) > 1 else np.nan,
               **{f"nora3_{kk}" if kk not in ("lat", "lon") else kk: v for kk, v in lab.items()},
               "nora3_t0": labels.attrs["t0"], "nora3_time_weight": labels.attrs["weight"]}
        stack = np.stack([sig[i][win] for i in range(len(pols))] + [inc[win]])
        if stack.shape[1:] != (2 * half, 2 * half) or np.isnan(stack).any():
            row["status"] = "skipped: patch outside swath or no-data"
        else:
            row["status"] = "ok"
            row["npz_index"] = len(patches)
            db = 10 * np.log10(stack[:-1])
            patches.append(np.concatenate([db, stack[-1:]]).astype(np.float16))
            row.update({"vv_db_mean": float(db[0].mean()), "vh_db_mean": float(db[1].mean()) if len(pols) > 1 else np.nan,
                        "incidence_deg": float(stack[-1].mean())})
        h, te, depth = row["nora3_hs"], row["nora3_tmp"], row["nora3_model_depth"]
        row["P_deep_kWm"] = float(deep_water_power(h, te) / 1e3)
        row["P_finite_kWm"] = float(finite_depth_power(h, te, depth) / 1e3)
        # 0 = waves travel along the satellite track, 90 = across it (range-travelling)
        row["wave_to_track_deg"] = float(abs((row["nora3_Pdir"] - heading + 90) % 180 - 90))
        rows.append(row)
    if patches:
        np.savez_compressed(odir / f"{tag}.npz", patches=np.stack(patches), channels=np.array(CHANNELS[:len(pols)] + ["incidence_deg"]))
    df = pd.DataFrame(rows)
    df.to_parquet(odir / f"{tag}.parquet")
    return df


SPLIT_PATTERN = ["train", "val", "train", "test", "train"]  # 60 / 20 / 20


def assign_split(df: pd.DataFrame, energy_col: str = "P_finite_kWm") -> pd.Series:
    """Train/val/test by whole ISO weeks, stratified by wave energy.

    All samples in one calendar week share a split (all patches of a scene, and
    the scenes a day or two apart that see the same storm, so no leakage).
    Weeks are ranked by their mean log wave power over all regions and dealt
    out in the repeating pattern train, val, train, test, train. Each split then
    gets weeks from calm to stormy and from every season, instead of one split
    receiving the few extreme storms by chance. Leave-one-region-out is a
    separate experiment on top of this.
    """
    t = pd.to_datetime(df["sar_time"])
    week = t.dt.isocalendar().year.astype(str) + "-W" + t.dt.isocalendar().week.astype(int).astype(str).str.zfill(2)
    score = np.log1p(df[energy_col].astype(float)).groupby(week).mean().sort_values()
    order = {w: SPLIT_PATTERN[i % len(SPLIT_PATTERN)] for i, w in enumerate(score.index)}
    return week.map(order)


def load_index(ds_cfg: dict) -> pd.DataFrame:
    """All per-scene parquet rows of a dataset, with the npz path for each patch."""
    root = DATA_PROCESSED / f"dataset_{ds_cfg['name']}"
    parts = []
    for p in sorted(root.glob("*/*.parquet")):
        df = pd.read_parquet(p)
        df["npz_path"] = str(p.with_suffix(".npz"))
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
