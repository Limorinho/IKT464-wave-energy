"""EDA stage: systematic outlier screen and quality-control decisions.

Runs after the dataset is built and the patch statistics are computed
(scripts/make_features.py), and BEFORE the ML-ready step (scripts/make_ml_ready.py),
which applies the decisions written here.

Four screens, each on every patch:
  1. Labels: NORA3 values outside physical ranges; the most extreme sea states listed.
  2. Radar against physics: VV and VH brightness compared with the median of patches
     with the same NORA3 wind speed, incidence angle and wind direction relative to
     the radar look (an empirical version of the CMOD5.N relation). Large residuals
     are either artefacts or real local features (slicks, rain cells, fronts).
  3. Feature space: patches that are unusual across all 20 features at once
     (isolation forest, 1% most unusual).
  4. Known artefacts: bright targets (ships), sub-swath seams, repeated frames
     (the same acquisition seen in two overlapping frames < 60 s apart).

Decision rule: a patch is EXCLUDED only when it is an artefact of the instrument or
the processing (ships, seams, repeated frames). Real but rare conditions (storms,
slicks, fronts) are KEPT: they are part of what the model must handle, and the
largest storms carry most of the wave energy.

Usage:  uv run python scripts/eda_outliers.py
Outputs (data/processed/dataset_<name>/)
  qc.parquet         one row per patch: screens, flags, exclude (bool), reason
  qc_summary.json    counts per screen and decision
  figures/eda_outliers_<name>.png   residual distributions and example patches
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config

FEATURES = [
    "vv_db_linmean", "vv_db_std", "vv_db_p10", "vv_db_p50", "vv_db_p90", "vv_nvar",
    "vh_db_linmean", "vh_db_std", "vh_db_p10", "vh_db_p50", "vh_db_p90", "vh_nvar",
    "vh_minus_vv_db", "incidence_deg",
    "vv_spec_100_200m", "vv_spec_200_400m", "vv_spec_400_800m",
    "vv_spec_peak_wavelength_m", "vv_spec_peak_contrast", "vh_floor_frac",
]
RANGES = {"nora3_hs": (0, 20), "nora3_tmp": (1, 25), "nora3_tp": (1, 30), "nora3_ff": (0, 50),
          "P_finite_kWm": (0, 5000), "nora3_model_depth": (10, 4000)}
RESID_SIGMA = 5.0          # robust standard deviations for a physics outlier
REPEAT_SECONDS = 60


def repeated_frames(d: pd.DataFrame) -> pd.Series:
    """True for the second (and later) copy of the same patch from overlapping frames."""
    s = d.sort_values(["region", "patch_id", "sar_time"])
    gap = s.groupby(["region", "patch_id"]).sar_time.diff().dt.total_seconds()
    return (gap < REPEAT_SECONDS).reindex(d.index).fillna(False)


def physics_residuals(d: pd.DataFrame) -> pd.DataFrame:
    """VV and VH minus the median of patches with similar wind, incidence and relative direction."""
    wind_from = (d.nora3_dd + 180) % 360           # NORA3 dd = direction the wind blows to
    look_az = (d.heading_deg + 90) % 360            # Sentinel-1 looks right of its track
    phi = (wind_from - look_az) % 360
    phi_fold = np.minimum(phi, 360 - phi)           # 0 upwind ... 180 downwind
    keys = [pd.cut(d.nora3_ff, np.r_[0, 2.01, np.arange(3, 26, 1), 60]),
            pd.cut(d.incidence_deg, np.arange(29, 47, 1)),
            pd.cut(phi_fold, [0, 45, 90, 135, 180], include_lowest=True)]
    out = pd.DataFrame(index=d.index)
    for ch in ("vv", "vh"):
        x = d[f"{ch}_db_linmean"]
        med = x.groupby(keys, observed=True).transform("median")
        r = x - med
        mad = (r - r.median()).abs().median() * 1.4826
        out[f"{ch}_resid_db"] = r
        out[f"{ch}_resid_z"] = r / mad
    return out


def show(ax, row, title):
    x = np.load(row.npz_path)["patches"][int(row.npz_index)].astype(np.float32)[0]
    ax.imshow(x, cmap="gray", vmin=np.percentile(x, 2), vmax=np.percentile(x, 98))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7.5)


def main():
    cfg = load_config()
    name = cfg["dataset"]["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    d = pd.read_parquet(root / "features.parquet")
    d["sar_time"] = pd.to_datetime(d.sar_time)

    qc = d[["region", "scene", "patch_id", "sar_time"]].copy()
    # 1. Labels
    bad = pd.Series(False, index=d.index)
    for col, (lo, hi) in RANGES.items():
        bad |= ~d[col].between(lo, hi)
    qc["label_out_of_range"] = bad
    # 2. Physics residuals
    qc = qc.join(physics_residuals(d))
    qc["physics_outlier"] = (qc.vv_resid_z.abs() > RESID_SIGMA) | (qc.vh_resid_z.abs() > RESID_SIGMA)
    # 3. Feature space
    X = d[FEATURES].to_numpy()
    X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0)
    iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=0, n_jobs=32).fit(X)
    qc["feature_score"] = -iso.score_samples(X)
    qc["feature_outlier"] = iso.predict(X) == -1
    # 4. Known artefacts
    qc["ship"] = d.flag_bright_target
    qc["seam"] = d.flag_subswath_seam
    qc["repeated_frame"] = repeated_frames(d)
    qc["wind_floor"] = d.flag_wind_floor

    # Decision: exclude artefacts only
    qc["exclude"] = qc.ship | qc.seam | qc.repeated_frame | qc.label_out_of_range
    qc["reason"] = np.select([qc.label_out_of_range, qc.ship, qc.seam, qc.repeated_frame],
                             ["label out of range", "ship or platform", "sub-swath seam", "repeated frame"], "")
    qc.to_parquet(root / "qc.parquet")

    # What the unexplained outliers are: compare with conditions
    new_phys = qc.physics_outlier & ~qc.ship & ~qc.seam
    new_feat = qc.feature_outlier & ~qc.ship & ~qc.seam
    summary = {
        "patches": len(qc),
        "label_out_of_range": int(qc.label_out_of_range.sum()),
        "ships": int(qc.ship.sum()), "seams": int(qc.seam.sum()), "repeated_frames": int(qc.repeated_frame.sum()),
        "wind_floor_kept": int(qc.wind_floor.sum()),
        "physics_outliers": int(qc.physics_outlier.sum()),
        "physics_outliers_explained_by_ship_or_seam": int((qc.physics_outlier & (qc.ship | qc.seam)).sum()),
        "physics_outliers_other": int(new_phys.sum()),
        "physics_outliers_other_median_wind": round(float(d.loc[new_phys, "nora3_ff"].median()), 1),
        "physics_outliers_other_too_bright": int((new_phys & (qc.vv_resid_z > 0)).sum()),
        "feature_outliers": int(qc.feature_outlier.sum()),
        "feature_outliers_other": int(new_feat.sum()),
        "feature_outliers_other_median_hs": round(float(d.loc[new_feat, "nora3_hs"].median()), 2),
        "feature_outliers_other_median_wind": round(float(d.loc[new_feat, "nora3_ff"].median()), 1),
        "excluded": int(qc.exclude.sum()),
        "excluded_by_reason": qc.loc[qc.exclude, "reason"].value_counts().to_dict(),
        "kept": int((~qc.exclude).sum()),
        "largest_sea_states": d.nlargest(5, "P_finite_kWm")[["region", "sar_time", "nora3_hs", "nora3_tmp", "P_finite_kWm"]]
                               .assign(sar_time=lambda x: x.sar_time.astype(str)).round(2).to_dict("records"),
        "decision_rule": "exclude only instrument/processing artefacts (ships, seams, repeated frames, impossible labels); keep real rare conditions",
    }
    (root / "qc_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))

    # Figure: residual distributions + examples of unexplained outliers
    d = d.join(qc[["vv_resid_db", "vv_resid_z", "vh_resid_z", "feature_score"]])
    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(3, 6, hspace=0.45, wspace=0.12)
    ax = fig.add_subplot(gs[0, :3])
    clean = ~qc.ship & ~qc.seam
    ax.hist(qc.loc[clean, "vv_resid_db"], bins=np.arange(-15, 15.25, 0.25), color="#8c9399", label="other patches")
    ax.hist(qc.loc[qc.ship, "vv_resid_db"], bins=np.arange(-15, 15.25, 0.25), color="#c0392b", alpha=0.8, label="ships")
    ax.hist(qc.loc[qc.seam, "vv_resid_db"], bins=np.arange(-15, 15.25, 0.25), color="#e8a33d", alpha=0.8, label="seams")
    ax.set(yscale="log", xlabel="VV brightness minus expected for wind, angle and direction [dB]", ylabel="patches",
           title="Screen 2: radar brightness against the wind response")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[0, 3:])
    ax.scatter(d.nora3_ff, d.vv_resid_db, s=1, alpha=0.15, c="#8c9399")
    o = d[new_phys]
    ax.scatter(o.nora3_ff, o.vv_resid_db, s=4, c="#1e78c8", label=f"physics outliers not explained ({len(o)})")
    ax.set(xlabel="NORA3 wind speed [m/s]", ylabel="VV residual [dB]", title="Unexplained outliers occur at low wind")
    ax.legend(fontsize=8)
    rng = np.random.default_rng(0)
    ex_p = d[new_phys].iloc[rng.choice(new_phys.sum(), size=min(6, new_phys.sum()), replace=False)]
    for i, (_, r) in enumerate(ex_p.iterrows()):
        show(fig.add_subplot(gs[1, i]), r, f"physics outlier {r.vv_resid_db:+.1f} dB\n{r.region[:5]} {r.sar_time:%Y-%m-%d}, "
                                           f"wind {r.nora3_ff:.1f}, Hs {r.nora3_hs:.1f}")
    ex_f = d[new_feat].nlargest(6, "feature_score")
    for i, (_, r) in enumerate(ex_f.iterrows()):
        show(fig.add_subplot(gs[2, i]), r, f"feature outlier\n{r.region[:5]} {r.sar_time:%Y-%m-%d}, "
                                           f"wind {r.nora3_ff:.1f}, Hs {r.nora3_hs:.1f}")
    fig.suptitle(f"EDA outlier screen, dataset {name}: rows 2-3 show outliers that are NOT ships or seams (VV, 5.12 km)",
                 fontsize=11)
    out = FIGURES / f"eda_outliers_{name}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
