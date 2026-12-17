"""Shared helpers for the neural-network models (MLP and CNN).

All models read the ML-ready table (scripts/make_ml_ready.py) and predict
y = ln(P_finite [kW/m]). Test predictions are saved per model under
data/processed/dataset_<name>/predictions/<model>.parquet so that
scripts/compare_models.py can score every model the same way.
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

REGIONS = ["south_sn2", "west_stad", "north_lofoten"]
PRED_COLS = ["region", "scene", "patch_id", "sar_time", "split", "logP"]


def r2(y, p) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def scores(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {"r2": round(r2(y, p), 3), "rmse_log": round(float(np.sqrt(np.mean((y - p) ** 2))), 3),
            "bias_log": round(float(np.mean(p - y)), 3),
            "typical_error_factor": round(float(np.exp(np.median(np.abs(y - p)))), 2), "n": int(len(y))}


def _load_file(args):
    path, idx = args
    with np.load(path) as z:
        return z["patches"][idx]


def load_patches(df: pd.DataFrame, workers: int = 32) -> np.ndarray:
    """float16 array [n, 3, 256, 256] in the row order of df (reads each npz file once)."""
    order = df.reset_index(drop=True)
    groups = list(order.groupby("npz_path", sort=False))
    out = None
    with ProcessPoolExecutor(workers) as pool:
        for (path, g), arr in zip(groups, pool.map(_load_file, [(p, g.npz_index.astype(int).to_numpy()) for p, g in groups],
                                                    chunksize=16)):
            if out is None:
                out = np.empty((len(order),) + arr.shape[1:], dtype=np.float16)
            out[g.index.to_numpy()] = arr
    return out


def context_features(df: pd.DataFrame) -> np.ndarray:
    """Non-image context for the CNN context branch: region (one-hot) and season (month on a circle).

    Only information that is known without NORA3 is used, so the model still estimates
    wave power from satellite data and metadata alone.
    """
    month = pd.to_datetime(df.sar_time).dt.month.to_numpy()
    reg = np.stack([(df.region == r).to_numpy() for r in REGIONS], 1).astype(np.float32)
    return np.c_[reg, np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)].astype(np.float32)


def save_predictions(root, name: str, rows: pd.DataFrame, pred: np.ndarray, split: str = "test") -> None:
    """Test predictions go to predictions/<name>.parquet, validation predictions to <name>_val.parquet.

    The validation predictions are used to estimate the retransformation (smearing) factor."""
    d = root / "predictions"
    d.mkdir(exist_ok=True)
    suffix = "" if split == "test" else f"_{split}"
    rows[PRED_COLS].assign(pred=np.asarray(pred, float)).to_parquet(d / f"{name}{suffix}.parquet")


def smearing_factor(y_val, p_val) -> float:
    """Duan (1983) smearing estimate: mean of exp(residual) on held-out (validation) data.

    Multiplying exp(prediction of ln P) by this factor gives an unbiased estimate of the mean
    wave power. Validation residuals are used instead of training residuals because flexible
    models fit the training data too closely, which would make the factor too small."""
    r = np.asarray(y_val, float) - np.asarray(p_val, float)
    return float(np.mean(np.exp(r)))


def mean_ratio_factor(y_val, p_val) -> float:
    """Ratio-of-means correction: sum(P) / sum(exp(prediction)) on held-out (validation) data.

    Used as the main retransformation correction. It makes the mean wave power unbiased on the
    validation weeks by construction, weighting each patch by its energy. The smearing estimate
    weights all patches equally and assumes the error spread is the same in calm and stormy seas;
    on the validation weeks the spread is about twice as large in the calmest fifth of the patches
    as in the stormiest fifth, so the smearing factor is dominated by calm seas that carry little
    energy, and overcorrects the mean."""
    return float(np.exp(np.asarray(y_val, float)).sum() / np.exp(np.asarray(p_val, float)).sum())
