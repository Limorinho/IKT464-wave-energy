"""Independent correctness checks on data extraction and machine learning.

Each check tries to find a mistake rather than confirm the pipeline.

Usage:  PYTHONPATH=scripts uv run python scripts/audit_checks.py
Output: data/processed/dataset_<name>/audit.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import xgboost as xgb
from rasterio.windows import Window
from scipy.interpolate import griddata
from xgb_baseline import FEATURES, LINEAR, r2

from wave_energy import nora3_cache
from wave_energy import sentinel1 as s1
from wave_energy.config import DATA_PROCESSED, DATA_RAW, load_config
from wave_energy.wave_power import finite_depth_power

XGB = dict(n_estimators=285, learning_rate=0.03, max_depth=6, subsample=0.8, colsample_bytree=0.8,
           min_child_weight=5, tree_method="hist", n_jobs=32, random_state=0)


def fit_xgb(tr, te, cols=FEATURES):
    return xgb.XGBRegressor(**XGB).fit(tr[cols], tr.logP).predict(te[cols])


def extraction_checks(cfg, d, idx, root):
    out = {}
    # NORA3 coverage
    start, end = pd.Timestamp(cfg["dataset"]["start"]), pd.Timestamp(cfg["dataset"]["end"])
    h = pd.read_parquet(DATA_PROCESSED / f"nora3_regions_hourly_{start:%Y}_{end:%Y}.parquet")
    exp = pd.date_range(start, end + pd.Timedelta(hours=23), freq="h")
    out["nora3_hours_expected"] = len(exp)
    out["nora3_hours_per_region"] = h.groupby("region").time.nunique().to_dict()
    out["nora3_duplicate_rows"] = int(h.duplicated(["region", "time"]).sum())
    out["nora3_missing_hs"] = int(h.hs.isna().sum())
    # Wave power recomputed for every patch
    p = finite_depth_power(d.nora3_hs, d.nora3_tmp, d.nora3_model_depth) / 1e3
    out["wave_power_recomputed_max_abs_diff_kWm"] = float(np.abs(p - d.P_finite_kWm).max())
    # Labels in the index against the cache, for every patch of 2024 (built by a different code path)
    y = d[d.sar_time.dt.year == 2024]
    diffs = []
    for (reg, t), g in y.groupby(["region", "sar_time"]):
        lab = nora3_cache.labels_at(cfg, reg, t, ["hs", "tmp", "ff"])
        k = g.patch_id.to_numpy()
        diffs.append(np.abs(lab.hs.to_numpy()[k] - g.nora3_hs.to_numpy()).max())
    out["labels_2024_vs_cache"] = {"patches": len(y), "max_abs_diff_hs_m": float(np.max(diffs))}
    # Time interpolation
    t0 = pd.to_datetime(d.nora3_t0)
    out["label_time_offset_max_min"] = float(((d.sar_time - t0).dt.total_seconds() / 60).max())
    # Patch files
    shapes, n = set(), 0
    for path in sorted({*d.npz_path}):
        with np.load(path) as z:
            a = z["patches"]
        shapes.add(tuple(a.shape[1:]))
        n += len(a)
    out["patch_shapes"] = [list(s) for s in shapes]
    out["patches_in_files"] = n
    out["patches_in_index"] = len(d)
    # Near-duplicates: consecutive frames of one orbit pass covering the same region
    s = d[["region", "sar_time", "scene"]].drop_duplicates().sort_values(["region", "sar_time"])
    gap = s.groupby("region").sar_time.diff().dt.total_seconds()
    out["acquisitions"] = int(len(s))
    out["consecutive_frames_within_60s"] = int((gap < 60).sum())
    d2 = d.sort_values(["region", "patch_id", "sar_time"])
    g2 = d2.groupby(["region", "patch_id"]).sar_time.diff().dt.total_seconds()
    out["patches_repeated_within_60s"] = int((g2 < 60).sum())
    pass_id = (gap.isna() | (gap >= 60)).cumsum()
    out["distinct_orbit_passes"] = int(pass_id.max())
    out["distinct_orbit_passes_per_region"] = s.assign(p=pass_id).groupby("region").p.nunique().to_dict()
    return out, d2.index[~(g2 < 60)]


def geometry_check(cfg, d):
    """Recompute patch brightness straight from the raw image, without the warp."""
    scene = "S1A_IW_GRDH_1SDV_20240128T061213_20240128T061238_052303_0652DF_A3F4_COG.SAFE"
    base = DATA_RAW / "sentinel1" / scene
    tif = next((base / "measurement").glob("*-vv-*.tiff"))
    ann = next((base / "annotation").glob("s1*-vv-*.xml"))
    cal = next((base / "annotation" / "calibration").glob("calibration-*-vv-*.xml"))
    noi = next((base / "annotation" / "calibration").glob("noise-*-vv-*.xml"))
    geo = s1.read_geolocation_grid(ann)
    lines, pixels, lut = s1.read_sigma0_lut(cal)
    rows = []
    with rasterio.open(tif) as src:
        for r in d[d.scene == scene].itertuples():
            pts = (geo.longitude.values, geo.latitude.values)
            row = float(griddata(pts, geo.line.values, (r.lon, r.lat)))
            col = float(griddata(pts, geo.pixel.values, (r.lon, r.lat)))
            w = 200  # half-width in 10 m pixels, inside the 5.12 km patch at any rotation
            win = Window(int(col) - w, int(row) - w, 2 * w, 2 * w)
            dn = src.read(1, window=win).astype(float)
            ri = np.arange(win.row_off, win.row_off + win.height)
            ci = np.arange(win.col_off, win.col_off + win.width)
            a_col = np.vstack([np.interp(ci, pixels, v) for v in lut])
            a = np.vstack([np.interp(ri, lines, a_col[:, k]) for k in range(len(ci))]).T
            sig = (dn**2 - s1.noise_power(noi, ri, ci)) / a**2
            rows.append({"region": r.region, "patch": r.patch_id, "raw_db": 10 * np.log10(sig.mean()), "dataset_db": r.vv_db_linmean})
    t = pd.DataFrame(rows)
    return {"patches": len(t), "mean_abs_diff_db": float((t.raw_db - t.dataset_db).abs().mean()),
            "max_abs_diff_db": float((t.raw_db - t.dataset_db).abs().max())}


def ml_checks(m):
    out = {}
    tr, va, te = (m[m.split == s] for s in ("train", "val", "test"))
    week = lambda x: x.sar_time.dt.isocalendar().year.astype(str) + "-" + x.sar_time.dt.isocalendar().week.astype(str)  # noqa: E731
    wk = {s: set(week(g)) for s, g in (("train", tr), ("val", va), ("test", te))}
    out["split"] = {"weeks": {k: len(v) for k, v in wk.items()},
                    "weeks_shared_train_test": len(wk["train"] & wk["test"]),
                    "scenes_shared_train_test": len(set(tr.scene) & set(te.scene))}
    # Time distance between test samples and the nearest training sample
    tt = np.sort(tr.sar_time.unique())
    pos = np.searchsorted(tt, te.sar_time.to_numpy())
    near = np.minimum(np.abs(te.sar_time.to_numpy() - tt[np.clip(pos - 1, 0, len(tt) - 1)]),
                      np.abs(tt[np.clip(pos, 0, len(tt) - 1)] - te.sar_time.to_numpy())) / np.timedelta64(1, "D")
    out["split"]["test_within_1_day_of_train_share"] = float((near < 1).mean())
    y = te.logP.to_numpy()
    p = fit_xgb(tr, te)
    out["headline_r2_log"] = round(r2(y, p), 3)
    # Purged split: remove training samples within 3 days of any test sample
    te_t = np.sort(te.sar_time.unique())
    pos = np.searchsorted(te_t, tr.sar_time.to_numpy())
    dist = np.minimum(np.abs(tr.sar_time.to_numpy() - te_t[np.clip(pos - 1, 0, len(te_t) - 1)]),
                      np.abs(te_t[np.clip(pos, 0, len(te_t) - 1)] - tr.sar_time.to_numpy())) / np.timedelta64(1, "D")
    trp = tr[dist >= 3]
    out["purged_3_days"] = {"train_kept": len(trp), "r2_log": round(r2(y, fit_xgb(trp, te)), 3)}
    # Baselines without the image
    clim = tr.groupby(["region", tr.sar_time.dt.month]).logP.mean()
    pc = clim.reindex(pd.MultiIndex.from_arrays([te.region, te.sar_time.dt.month])).to_numpy()
    out["baselines_r2_log"] = {"mean_of_train": round(r2(y, np.full_like(y, tr.logP.mean())), 3),
                               "region_and_month_climatology": round(r2(y, pc), 3)}
    # Physical scale
    kw, pk = np.exp(y), np.exp(p)
    out["kW_scale"] = {"r2": round(r2(kw, pk), 3), "true_mean_kWm": round(float(kw.mean()), 1), "pred_mean_kWm": round(float(pk.mean()), 1),
                       "pred_over_true_mean": round(float(pk.mean() / kw.mean()), 3)}
    # Uncertainty: bootstrap whole weeks (samples in a week are not independent)
    wks = week(te).to_numpy()
    uniq = np.unique(wks)
    groups = [np.where(wks == w)[0] for w in uniq]
    rng = np.random.default_rng(0)
    bs = [r2(y[i], p[i]) for i in (np.concatenate([groups[j] for j in rng.integers(0, len(uniq), len(uniq))]) for _ in range(2000))]
    out["r2_week_bootstrap_95"] = [round(float(np.percentile(bs, q)), 3) for q in (2.5, 97.5)]
    out["test_weeks"] = int(len(uniq))
    out["linear_check"] = round(r2(y, (lambda X: X(te) @ np.linalg.lstsq(X(tr), tr.logP.to_numpy(), rcond=None)[0])(lambda df: np.c_[np.ones(len(df)), df[LINEAR].to_numpy()])), 3)
    return out


def main():
    cfg = load_config()
    root = DATA_PROCESSED / f"dataset_{cfg['dataset']['name']}"
    idx = pd.read_parquet(root / "index.parquet")
    d = pd.read_parquet(root / "features.parquet")
    d["sar_time"] = pd.to_datetime(d.sar_time)
    ext, _ = extraction_checks(cfg, d, idx, root)
    m = pd.read_parquet(root / "ml_ready.parquet")  # repeated frames, ships and seams already removed
    m["sar_time"] = pd.to_datetime(m.sar_time)
    res = {"extraction": ext, "geometry_raw_vs_dataset": geometry_check(cfg, d), "ml": ml_checks(m)}
    Path(root / "audit.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
