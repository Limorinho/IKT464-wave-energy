"""Dataset stage: patch statistics (features) and artefact detections for every patch.

No patches are removed and no split is made here: the EDA stage (scripts/eda_verify.py,
scripts/eda_outliers.py, ...) looks at these numbers and decides what is an artefact,
and the ML-ready stage (scripts/make_ml_ready.py) applies that decision, splits the data
and computes the normalisation statistics.

Usage:  uv run python scripts/make_features.py [--workers 32]

Output (data/processed/dataset_<name>/)
  features.parquet     one row per patch inside the swath: index columns, labels, 20 SAR features,
                       detections, logP and per-patch channel means (for normalisation later)
Detections
  flag_bright_target   ship or platform: a pixel more than 20 standard deviations above the local sea
                       (two-parameter CFAR, features.cfar_max_z); flag_bright_target_old = old rule (VV > 0 dB)
  flag_wind_floor      NORA3 wind is at its 2.0 m/s floor (true wind <= 2 m/s)
  flag_subswath_seam   straight brightness step > 0.5 dB along a whole IW sub-swath join (residual noise)
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, load_config
from wave_energy.features import CFAR_THRESHOLD, patch_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("make_features")


def file_features(args):
    path, npz_indices = args
    patches = np.load(path)["patches"]
    rows = []
    for k in npz_indices:
        p = patches[k].astype(np.float32)
        f = patch_features(p)
        for i, ch in enumerate(("vv", "vh", "inc")):  # per-patch pixel moments, for normalisation stats
            c = p[i].astype(np.float64)
            f[f"px_mean_{ch}"], f[f"px_sq_{ch}"] = float(c.mean()), float((c ** 2).mean())
        rows.append(f)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    cfg = load_config()
    root = DATA_PROCESSED / f"dataset_{cfg['dataset']['name']}"
    idx = pd.read_parquet(root / "index.parquet")
    ok = idx[idx.status == "ok"].drop(columns=["split"], errors="ignore").copy()  # split is made in make_ml_ready.py
    ok["npz_index"] = ok["npz_index"].astype(int)
    groups = list(ok.groupby("npz_path", sort=True))
    log.info("%d patches in %d files", len(ok), len(groups))

    feats = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [(p, g.npz_index.tolist()) for p, g in groups]
        for (path, g), rows in zip(groups, pool.map(file_features, jobs, chunksize=8)):
            feats.append(pd.DataFrame(rows, index=g.index))
    F = pd.concat(feats).loc[ok.index]
    F = F.drop(columns=[c for c in F.columns if c in ok.columns])  # e.g. incidence_deg is already in the index
    out = pd.concat([ok, F], axis=1)
    out["flag_bright_target"] = out["ship_cfar_z"] > CFAR_THRESHOLD   # ships/platforms (CFAR)
    out["flag_bright_target_old"] = out["n_bright_px"] > 0            # old rule, for the sensitivity test
    out["flag_wind_floor"] = out["nora3_ff"] <= 2.0 + 1e-6
    out["flag_subswath_seam"] = out["seam_is_seam"].astype(bool)
    out["logP"] = np.log(out["P_finite_kWm"].clip(lower=0.05))
    out.to_parquet(root / "features.parquet")
    log.info("features: %s", out.shape)
    log.info("bright targets %d, wind floor %d, sub-swath seams %d", out.flag_bright_target.sum(),
             out.flag_wind_floor.sum(), out.flag_subswath_seam.sum())


if __name__ == "__main__":
    main()
