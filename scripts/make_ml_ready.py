"""ML-ready stage: apply the EDA decisions, split the data and compute normalisation statistics.

Runs after the EDA stage (scripts/eda_outliers.py writes qc.parquet with an `exclude`
decision per patch). Every model script reads only the output of this stage.

Steps
  1. Remove the patches the EDA stage marked as artefacts (ships, sub-swath seams,
     repeated frames, impossible labels). Real rare conditions are kept.
  2. Split by whole ISO weeks, ranked by wave energy (dataset.assign_split):
     train / val / test, about 60 / 20 / 20 % of the weeks.
  3. Normalisation statistics from the TRAINING patches only: per-channel pixel mean and
     std (for the CNN) and per-feature mean and std (for the MLP).

Usage:  uv run python scripts/make_ml_ready.py
Outputs (data/processed/dataset_<name>/)
  ml_ready.parquet   one row per kept patch: labels, features, split, npz path/index
  norm_stats.json    normalisation statistics (training split only)
  ml_ready.json      counts per step, split and region
"""

import json

import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, load_config
from wave_energy.dataset import assign_split

FEATURES = [
    "vv_db_linmean", "vv_db_std", "vv_db_p10", "vv_db_p50", "vv_db_p90", "vv_nvar",
    "vh_db_linmean", "vh_db_std", "vh_db_p10", "vh_db_p50", "vh_db_p90", "vh_nvar",
    "vh_minus_vv_db", "incidence_deg",
    "vv_spec_100_200m", "vv_spec_200_400m", "vv_spec_400_800m",
    "vv_spec_peak_wavelength_m", "vv_spec_peak_contrast", "vh_floor_frac",
]


def main():
    cfg = load_config()
    root = DATA_PROCESSED / f"dataset_{cfg['dataset']['name']}"
    d = pd.read_parquet(root / "features.parquet")
    qc = pd.read_parquet(root / "qc.parquet")
    assert d.index.equals(qc.index), "qc.parquet must come from the same features.parquet (rerun eda_outliers.py)"
    d = d.join(qc[["exclude", "reason"]])
    removed = d.loc[d.exclude, "reason"].value_counts().to_dict()
    m = d[~d.exclude].drop(columns=["exclude", "reason"]).copy()
    m["split"] = assign_split(m)
    m.to_parquet(root / "ml_ready.parquet")

    tr = m[m.split == "train"]
    mean = np.array([tr[f"px_mean_{c}"].mean() for c in ("vv", "vh", "inc")])
    sq = np.array([tr[f"px_sq_{c}"].mean() for c in ("vv", "vh", "inc")])
    stats = {
        "channels": ["vv_db", "vh_db", "incidence_deg"],
        "channel_mean": mean.round(4).tolist(), "channel_std": np.sqrt(sq - mean ** 2).round(4).tolist(),
        "logP_mean": round(float(tr.logP.mean()), 4), "logP_std": round(float(tr.logP.std()), 4),
        "computed_on": "train split of ml_ready.parquet, all pixels",
        "feature_mean": tr[FEATURES].mean().round(6).to_dict(),
        "feature_std": tr[FEATURES].std().round(6).to_dict(),
    }
    (root / "norm_stats.json").write_text(json.dumps(stats, indent=2))

    t = pd.to_datetime(m.sar_time)
    week = t.dt.isocalendar().year.astype(str) + "-W" + t.dt.isocalendar().week.astype(str)
    summary = {
        "patches_in": len(d), "removed": int(d.exclude.sum()), "removed_by_reason": removed, "kept": len(m),
        "split_patches": m.split.value_counts().to_dict(),
        "split_weeks": week.groupby(m.split).nunique().to_dict(),
        "split_mean_P_kWm": m.groupby("split").P_finite_kWm.mean().round(1).to_dict(),
        "split_by_region": pd.crosstab(m.region, m.split).to_dict(),
    }
    (root / "ml_ready.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
