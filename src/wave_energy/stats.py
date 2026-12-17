"""Agreement statistics between a model (e.g. NORA3) and observations."""

import numpy as np


def agreement(model, obs) -> dict:
    """Bias (model - obs), RMSE, Pearson r, scatter index and N on paired finite values."""
    m, o = np.asarray(model, dtype=float), np.asarray(obs, dtype=float)
    ok = np.isfinite(m) & np.isfinite(o)
    m, o = m[ok], o[ok]
    if m.size < 3:
        return {"n": int(m.size)}
    err = m - o
    rmse = float(np.sqrt(np.mean(err**2)))
    return {
        "n": int(m.size),
        "obs_mean": float(o.mean()),
        "model_mean": float(m.mean()),
        "bias": float(err.mean()),
        "rmse": rmse,
        "r": float(np.corrcoef(m, o)[0, 1]),
        "scatter_index": float(np.sqrt(np.mean((err - err.mean()) ** 2)) / o.mean()),
    }


def angle_diff_deg(a, b, period=360.0):
    """Signed smallest difference a - b for angles with the given period."""
    return (np.asarray(a) - np.asarray(b) + period / 2) % period - period / 2


def circular_agreement(model_deg, obs_deg, period=360.0) -> dict:
    d = angle_diff_deg(model_deg, obs_deg, period)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"n": 0}
    return {"n": int(d.size), "mean_diff": float(d.mean()), "mean_abs_diff": float(np.abs(d).mean()),
            "rmsd": float(np.sqrt(np.mean(d**2)))}
