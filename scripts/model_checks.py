"""Robustness checks on the first models, saved so they can be reproduced.

  1) Which matters more, the extra features or the flexible model? (2 x 2 comparison)
  2) Leakage check: train on shuffled labels; the test score must fall to about zero.
  3) Generalisation: train on two regions, test on the third (leave-one-region-out).

Usage:  uv run python scripts/model_checks.py
Output: data/processed/dataset_<name>/model_checks.json
"""

import json

import numpy as np
import pandas as pd
import xgboost as xgb
from xgb_baseline import FEATURES, LINEAR, r2

from wave_energy.config import DATA_PROCESSED, load_config

PARAMS = dict(n_estimators=400, learning_rate=0.05, max_depth=6, n_jobs=32, tree_method="hist", random_state=0)


def linear_r2(tr, te, cols):
    X = lambda df: np.c_[np.ones(len(df)), df[cols].to_numpy()]  # noqa: E731
    return r2(te.logP.to_numpy(), X(te) @ np.linalg.lstsq(X(tr), tr.logP.to_numpy(), rcond=None)[0])


def xgb_r2(tr, te, cols, y=None):
    model = xgb.XGBRegressor(**PARAMS).fit(tr[cols], tr.logP if y is None else y)
    return r2(te.logP.to_numpy(), model.predict(te[cols]))


def main():
    cfg = load_config()
    root = DATA_PROCESSED / f"dataset_{cfg['dataset']['name']}"
    d = pd.read_parquet(root / "ml_ready.parquet")
    tr, te = d[d.split == "train"], d[d.split == "test"]
    res = {
        "settings": PARAMS,
        "features_vs_model_r2": {
            "linear_3_averages": round(linear_r2(tr, te, LINEAR), 3),
            "linear_20_features": round(linear_r2(tr, te, FEATURES), 3),
            "xgboost_3_averages": round(xgb_r2(tr, te, LINEAR), 3),
            "xgboost_20_features": round(xgb_r2(tr, te, FEATURES), 3),
        },
        "shuffled_labels_r2": round(xgb_r2(tr, te, FEATURES, np.random.default_rng(0).permutation(tr.logP.to_numpy())), 3),
        "leave_one_region_out_r2": {
            reg: round(xgb_r2(d[d.region != reg], d[d.region == reg], FEATURES), 3) for reg in sorted(d.region.unique())
        },
    }
    (root / "model_checks.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
