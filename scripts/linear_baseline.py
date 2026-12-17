"""Linear baseline: how much of the wave power can patch-average radar brightness explain?

Fits ordinary least squares on the training weeks and scores on the test weeks
(target: log wave power, finite depth). Compares
  - SAR patch means: VV, VH and incidence angle
  - NORA3 10 m wind speed alone (reference: "what a wind meter would give")

Usage:  uv run python scripts/linear_baseline.py

Outputs
  data/processed/dataset_<name>/linear_baseline.json
  figures/linear_baseline_<name>.png
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config

MODELS = {
    "SAR patch means (VV, VH, incidence)": ["vv_db_mean", "vh_db_mean", "incidence_deg"],
    "NORA3 wind speed only (reference)": ["nora3_ff"],
}


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], target: str):
    X = lambda df: np.c_[np.ones(len(df)), df[cols].to_numpy()]  # noqa: E731
    coef = np.linalg.lstsq(X(train), train[target].to_numpy(), rcond=None)[0]
    return X(test) @ coef


def r2(y, p) -> float:
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))


def main():
    cfg = load_config()
    name = cfg["dataset"]["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    d = pd.read_parquet(root / "ml_ready.parquet")  # ML-ready stage: artefacts removed, split made
    train, test = d[d.split == "train"], d[d.split == "test"]

    results, preds = {}, {}
    for label, cols in MODELS.items():
        p = fit_predict(train, test, cols, "logP")
        preds[label] = p
        y = test["logP"].to_numpy()
        results[label] = {
            "features": cols,
            "r2_test": round(r2(y, p), 3),
            "median_error_factor": round(float(np.exp(np.median(np.abs(y - p)))), 2),
            "r2_test_by_region": {reg: round(r2(y[m], p[m]), 3)
                                  for reg in sorted(test.region.unique())
                                  for m in [(test.region == reg).to_numpy()]},
        }
    meta = {"target": "log(P_finite_kWm)", "fit": "ordinary least squares on train weeks",
            "scored_on": "test weeks", "n_train": len(train), "n_test": len(test), "models": results}
    (root / "linear_baseline.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))

    fig, axs = plt.subplots(1, len(MODELS), figsize=(6 * len(MODELS), 5.5), sharex=True, sharey=True)
    y_kw = test["P_finite_kWm"].to_numpy()
    for ax, (label, p) in zip(axs, preds.items()):
        ax.scatter(y_kw, np.exp(p), s=3, alpha=0.25)
        lim = [0.3, 1000]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim,
               xlabel="NORA3 wave power [kW/m] (test weeks)", ylabel="predicted wave power [kW/m]")
        res = results[label]
        ax.set_title(f"{label}\nR² = {res['r2_test']:.2f}, typical error ×{res['median_error_factor']}", fontsize=10)
        ax.grid(alpha=0.3, which="both")
    fig.suptitle(f"Linear baseline on dataset {name}: trained on {len(train):,} patches, tested on {len(test):,} "
                 "patches from unseen weeks", fontsize=11)
    fig.tight_layout()
    out = FIGURES / f"linear_baseline_{name}.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
