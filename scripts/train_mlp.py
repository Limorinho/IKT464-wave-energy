"""MLP baseline: the same 20 patch features as XGBoost, in a small neural network.

Input: 20 SAR features, standardised with the training-split mean and std (norm_stats.json) and
clipped to +-5 standard deviations.
Target: ln P_finite, standardised with the training mean and std.
Network: 20 -> 128 -> 128 -> 64 -> 1, ReLU, dropout 0.1.
Training: AdamW (lr 1e-3, weight decay 1e-4), batch 256, MSE loss, learning rate halved when the
validation loss stops improving for 10 epochs, early stopping after 30 epochs without improvement
(max 400). Five runs with different random seeds; the reported model is the average of the five,
and the spread between seeds is reported too.

Usage:  uv run python scripts/train_mlp.py
Outputs: data/processed/dataset_<name>/mlp.json, predictions/mlp.parquet
"""

import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from wave_energy.config import DATA_PROCESSED, load_config
from wave_energy.ml import r2, save_predictions, scores

FEATURES = [
    "vv_db_linmean", "vv_db_std", "vv_db_p10", "vv_db_p50", "vv_db_p90", "vv_nvar",
    "vh_db_linmean", "vh_db_std", "vh_db_p10", "vh_db_p50", "vh_db_p90", "vh_nvar",
    "vh_minus_vv_db", "incidence_deg",
    "vv_spec_100_200m", "vv_spec_200_400m", "vv_spec_400_800m",
    "vv_spec_peak_wavelength_m", "vv_spec_peak_contrast", "vh_floor_frac",
]
SEEDS = [0, 1, 2, 3, 4]
CLIP_SD = 5.0


def make_net():
    return nn.Sequential(nn.Linear(len(FEATURES), 128), nn.ReLU(), nn.Dropout(0.1),
                         nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.1),
                         nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))


def train_one(seed, Xtr, ytr, Xva, yva, dev):
    torch.manual_seed(seed)
    net = make_net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, wait, hist = np.inf, None, 0, []
    for epoch in range(400):
        net.train()
        perm = torch.randperm(len(Xtr), generator=g)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = nn.functional.mse_loss(net(Xtr[b]).squeeze(1), ytr[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(nn.functional.mse_loss(net(Xva).squeeze(1), yva))
        sched.step(v)
        hist.append(v)
        if v < best - 1e-5:
            best, wait = v, 0
            best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
        else:
            wait += 1
            if wait >= 30:
                break
    net.load_state_dict(best_state)
    return net, {"seed": seed, "epochs": epoch + 1, "best_val_mse_std_units": round(best, 4)}


def main():
    cfg = load_config()
    root = DATA_PROCESSED / f"dataset_{cfg['dataset']['name']}"
    d = pd.read_parquet(root / "ml_ready.parquet")
    st = json.loads((root / "norm_stats.json").read_text())
    mu, sd = pd.Series(st["feature_mean"])[FEATURES].to_numpy(), pd.Series(st["feature_std"])[FEATURES].to_numpy()
    ym, ys = st["logP_mean"], st["logP_std"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)  # noqa: E731
    sets = {s: d[d.split == s] for s in ("train", "val", "test")}
    # Standardised inputs are clipped to +-5 standard deviations: a few patches have extreme values in
    # heavy-tailed features (e.g. image variance), which an MLP would otherwise extrapolate wildly.
    X = {s: T(np.clip((g[FEATURES].to_numpy() - mu) / sd, -CLIP_SD, CLIP_SD)) for s, g in sets.items()}
    y = {s: T((g.logP.to_numpy() - ym) / ys) for s, g in sets.items()}

    preds, preds_val, runs = [], [], []
    for seed in SEEDS:
        net, info = train_one(seed, X["train"], y["train"], X["val"], y["val"], dev)
        with torch.no_grad():
            p = net(X["test"]).squeeze(1).cpu().numpy() * ys + ym
            preds_val.append(net(X["val"]).squeeze(1).cpu().numpy() * ys + ym)
        info["test_r2"] = round(r2(sets["test"].logP, p), 3)
        runs.append(info)
        preds.append(p)
        print(info, flush=True)
    p = np.mean(preds, 0)
    te = sets["test"]
    res = {"model": "MLP 20-128-128-64-1, 5 seeds averaged", "n_train": len(sets["train"]), "n_val": len(sets["val"]),
           "n_test": len(te), "runs": runs,
           "seed_r2_mean": round(float(np.mean([r["test_r2"] for r in runs])), 3),
           "seed_r2_std": round(float(np.std([r["test_r2"] for r in runs])), 3),
           "test": scores(te.logP, p)}
    (root / "mlp.json").write_text(json.dumps(res, indent=2))
    save_predictions(root, "mlp", te, p)
    save_predictions(root, "mlp", sets["val"], np.mean(preds_val, 0), split="val")
    print(json.dumps({k: res[k] for k in ("seed_r2_mean", "seed_r2_std", "test")}, indent=2))


if __name__ == "__main__":
    main()
