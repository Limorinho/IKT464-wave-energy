"""First XGBoost model: wave power from Sentinel-1 patch features only.

Train on the train weeks, early-stop on the val weeks, score on the test weeks.
Target: log wave power (finite depth). Patches with bright targets (ships) are
left out (see the ML-ready stage). Compared with the linear baseline on the same test weeks.

Usage:  uv run python scripts/xgb_baseline.py

Outputs
  data/processed/dataset_<name>/xgb_baseline.json
  figures/xgb_baseline_<name>.png      predicted vs NORA3, feature importance, error by region
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config
from wave_energy.ml import save_predictions

FEATURES = [
    "vv_db_linmean", "vv_db_std", "vv_db_p10", "vv_db_p50", "vv_db_p90", "vv_nvar",
    "vh_db_linmean", "vh_db_std", "vh_db_p10", "vh_db_p50", "vh_db_p90", "vh_nvar",
    "vh_minus_vv_db", "incidence_deg",
    "vv_spec_100_200m", "vv_spec_200_400m", "vv_spec_400_800m",
    "vv_spec_peak_wavelength_m", "vv_spec_peak_contrast", "vh_floor_frac",
]
LINEAR = ["vv_db_mean", "vh_db_mean", "incidence_deg"]


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))


def scores(y, p):
    return {"r2": round(r2(y, p), 3), "typical_error_factor": round(float(np.exp(np.median(np.abs(y - p)))), 2),
            "rmse_log": round(float(np.sqrt(np.mean((y - p) ** 2))), 3)}


def main():
    cfg = load_config()
    name = cfg["dataset"]["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    d = pd.read_parquet(root / "ml_ready.parquet")  # artefacts already removed in the ML-ready stage
    removed = json.loads((root / "ml_ready.json").read_text())["removed_by_reason"]
    n_excluded = int(removed.get("ship or platform", 0))
    n_seam = int(removed.get("sub-swath seam", 0))
    n_excl_total = int(sum(removed.values()))
    for r in ["west_stad", "north_lofoten"]:
        d[f"is_{r}"] = (d.region == r).astype(float)
    tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
    y_te = te.logP.to_numpy()

    model = xgb.XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, early_stopping_rounds=100,
                             tree_method="hist", n_jobs=32, random_state=0)
    model.fit(tr[FEATURES], tr.logP, eval_set=[(va[FEATURES], va.logP)], verbose=False)
    p_xgb = model.predict(te[FEATURES])

    X = lambda df: np.c_[np.ones(len(df)), df[LINEAR].to_numpy()]  # noqa: E731
    coef = np.linalg.lstsq(X(tr), tr.logP.to_numpy(), rcond=None)[0]
    p_lin = X(te) @ coef

    res = {
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "excluded_bright_target_patches": n_excluded,
        "excluded_subswath_seam_patches": n_seam,
        "excluded_total_patches": n_excl_total,
        "best_iteration": int(model.best_iteration),
        "test": {"linear_patch_means": scores(y_te, p_lin), "xgboost_features": scores(y_te, p_xgb)},
        "test_by_region": {reg: {"linear": scores(y_te[m], p_lin[m]), "xgboost": scores(y_te[m], p_xgb[m])}
                           for reg in sorted(te.region.unique()) for m in [(te.region == reg).to_numpy()]},
    }
    swell = (te.nora3_hs_swell ** 2 / te.nora3_hs ** 2).to_numpy()
    for lab, m in [("wind_sea_dominated", swell < 0.5), ("swell_dominated", swell > 0.8)]:
        res["test"][f"xgboost_{lab}"] = scores(y_te[m], p_xgb[m])
        res["test"][f"linear_{lab}"] = scores(y_te[m], p_lin[m])
    imp = pd.Series(model.get_booster().get_score(importance_type="gain")).reindex(FEATURES).fillna(0)
    res["feature_importance_gain"] = (imp / imp.sum()).round(4).sort_values(ascending=False).to_dict()
    (root / "xgb_baseline.json").write_text(json.dumps(res, indent=2))
    for lab, p, pv in (("linear", p_lin, X(va) @ coef), ("xgboost", p_xgb, model.predict(va[FEATURES]))):
        save_predictions(root, lab, te, p)
        save_predictions(root, lab, va, pv, split="val")
    print(json.dumps({k: res[k] for k in ("n_train", "n_val", "n_test", "best_iteration", "test")}, indent=2))

    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    y_kw = np.exp(y_te)
    for ax, (lab, p) in zip(axs[:2], [("Linear: patch means", p_lin), ("XGBoost: 20 patch features", p_xgb)]):
        ax.scatter(y_kw, np.exp(p), s=3, alpha=0.25)
        lim = [0.3, 1000]
        ax.plot(lim, lim, "k--", lw=0.8)
        s = scores(y_te, p)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="NORA3 wave power [kW/m] (test weeks)",
               ylabel="predicted [kW/m]", title=f"{lab}\nR² = {s['r2']:.2f}, typical error ×{s['typical_error_factor']}")
        ax.grid(alpha=0.3, which="both")
    top = pd.Series(res["feature_importance_gain"]).head(12)[::-1]
    axs[2].barh(top.index, top.values)
    axs[2].set(xlabel="share of total gain", title="XGBoost feature importance (top 12)")
    fig.suptitle(f"First XGBoost model, dataset {name}: Sentinel-1 features only, tested on unseen weeks "
                 f"({len(te):,} patches, ships and sub-swath seams excluded)", fontsize=11)
    fig.tight_layout()
    out = FIGURES / f"xgb_baseline_{name}.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
