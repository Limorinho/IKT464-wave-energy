"""Evaluation stage of scripts/buoy_validation.py (see that file for the full description).

Steps
  1. Patches: one per satellite pass (when the pass is split over two catalogue frames, the
     first complete patch is kept), features as in make_features.py, and the same artefact rules
     as the ML-ready stage (CFAR ship/platform detector, sub-swath seams). Flagged patches are
     removed before scoring.
  2. Models, exactly as trained for the main results on the training weeks of the three regions:
     linear and XGBoost (same settings as xgb_baseline.py, refitted, deterministic), the MLP
     (train_mlp.py, 5 seeds) and the saved CNN (models/cnn_image.pt). The kW/m predictions are
     multiplied by each model's validation-week correction factor (model_comparison.json).
  3. Buoy wave power: Hm0 and Te = Tm01 x (NORA3 tmp / tm1 at the buoy cell), finite depth.
  4. Scores of each estimate against the buoy: R2 and RMSE of ln P, typical error factor, mean
     ratio, RMSE, scatter index and correlation in kW/m. NORA3 itself (at the buoy cell and at
     the patch cell) is scored the same way, which shows how good the labels are at this site.
     All images in 2020-2024 and only those in test weeks are reported separately.
"""

import json

import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, FIGURES
from wave_energy.features import CFAR_THRESHOLD, patch_features
from wave_energy.wave_power import finite_depth_power

LOGP_FLOOR = 0.05   # kW/m, as in make_features.py


def kw_scores(y_kw, p_kw):
    y, p = np.asarray(y_kw, float), np.asarray(p_kw, float)
    ly, lp = np.log(np.clip(y, LOGP_FLOOR, None)), np.log(np.clip(p, LOGP_FLOOR, None))
    return {"n": int(len(y)),
            "r2_log": round(float(1 - np.sum((ly - lp) ** 2) / np.sum((ly - ly.mean()) ** 2)), 3),
            "rmse_log": round(float(np.sqrt(np.mean((ly - lp) ** 2))), 3),
            "typical_error_factor": round(float(np.exp(np.median(np.abs(ly - lp)))), 2),
            "r_log": round(float(np.corrcoef(ly, lp)[0, 1]), 3),
            # R2 after removing the mean ln-ratio (a constant site factor): does the estimate follow
            # the buoy's ups and downs, apart from a fixed over- or underestimate at this site?
            "bias_log": round(float(np.mean(lp - ly)), 3),
            "r2_log_debiased": round(float(1 - np.sum((ly - lp + np.mean(lp - ly)) ** 2) / np.sum((ly - ly.mean()) ** 2)), 3),
            "mean_buoy_kWm": round(float(y.mean()), 1), "mean_est_kWm": round(float(p.mean()), 1),
            "mean_ratio": round(float(p.mean() / y.mean()), 3),
            "rmse_kWm": round(float(np.sqrt(np.mean((p - y) ** 2))), 1),
            "scatter_index": round(float(np.sqrt(np.mean((p - y) ** 2)) / y.mean()), 2),
            "r_kWm": round(float(np.corrcoef(y, p)[0, 1]), 3)}


def load_patch_table(out):
    import buoy_validation as bv
    sc = pd.read_csv(out / "scenes.csv", parse_dates=["sar_time"])
    b = pd.read_parquet(out / "build_rows.parquet")
    sc = sc.merge(b, on="name")
    sc = sc[sc.status == "ok"].sort_values("sar_time").reset_index(drop=True)
    # One patch per satellite pass: frames of the same pass start within ~30 s of each other
    sc["pass_id"] = (sc.sar_time.diff() > pd.Timedelta(minutes=2)).cumsum()
    n_frames = len(sc)
    sc = sc.drop_duplicates("pass_id").reset_index(drop=True)
    patches = np.stack([np.load(out / "patches" / f"{n[:-5]}.npy") for n in sc.name])
    feats = pd.DataFrame([patch_features(p) for p in patches])
    sc = pd.concat([sc, feats], axis=1)
    sc["vv_db_mean"] = patches[:, 0].astype(np.float64).mean((1, 2))
    sc["vh_db_mean"] = patches[:, 1].astype(np.float64).mean((1, 2))
    sc["flag_ship"] = sc.ship_cfar_z > CFAR_THRESHOLD
    sc["flag_seam"] = sc.seam_is_seam.astype(bool)
    sc = pd.concat([sc, bv.buoy_at(sc.sar_time)], axis=1)
    n3 = pd.read_parquet(out / "nora3.parquet").drop(columns=["sar_time"])
    sc = sc.merge(n3, on="name", how="left")
    return sc, patches, n_frames


def predict_all(d, patches):
    """ln P predictions of every model (trained on the three regions, as in the main results)."""
    import torch
    import xgboost as xgb
    import train_mlp
    import xgb_baseline as xb
    from train_cnn import Net, predict
    from wave_energy.config import load_config
    cfg = load_config()
    root = DATA_PROCESSED / f"dataset_{cfg['dataset']['name']}"
    ml = pd.read_parquet(root / "ml_ready.parquet")
    st = json.loads((root / "norm_stats.json").read_text())
    tr, va = ml[ml.split == "train"], ml[ml.split == "val"]
    preds = {}

    model = xgb.XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=5, early_stopping_rounds=100,
                             tree_method="hist", n_jobs=32, random_state=0)
    model.fit(tr[xb.FEATURES], tr.logP, eval_set=[(va[xb.FEATURES], va.logP)], verbose=False)
    preds["xgboost"] = model.predict(d[xb.FEATURES])
    X = lambda df: np.c_[np.ones(len(df)), df[xb.LINEAR].to_numpy()]  # noqa: E731
    coef = np.linalg.lstsq(X(tr), tr.logP.to_numpy(), rcond=None)[0]
    preds["linear"] = X(d) @ coef

    F = train_mlp.FEATURES
    mu, sd = pd.Series(st["feature_mean"])[F].to_numpy(), pd.Series(st["feature_std"])[F].to_numpy()
    ym, ys = st["logP_mean"], st["logP_std"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)  # noqa: E731
    Z = lambda df: T(np.clip((df[F].to_numpy() - mu) / sd, -train_mlp.CLIP_SD, train_mlp.CLIP_SD))  # noqa: E731
    Xtr, Xva, Xd = Z(tr), Z(va), Z(d)
    ytr, yva = T((tr.logP.to_numpy() - ym) / ys), T((va.logP.to_numpy() - ym) / ys)
    p = []
    for seed in train_mlp.SEEDS:
        net, _ = train_mlp.train_one(seed, Xtr, ytr, Xva, yva, dev)
        with torch.no_grad():
            p.append(net(Xd).squeeze(1).cpu().numpy() * ys + ym)
    preds["mlp"] = np.mean(p, 0)

    net = Net().to(dev).to(memory_format=torch.channels_last)
    net.load_state_dict(torch.load(root / "models" / "cnn_image.pt"))
    mean = torch.tensor(st["channel_mean"], device=dev).view(1, 3, 1, 1)
    std = torch.tensor(st["channel_std"], device=dev).view(1, 3, 1, 1)
    preds["cnn_image"] = predict(net, patches, None, mean, std, dev) * ys + ym

    factors = {k: v["correction_factor_val"]
               for k, v in json.loads((root / "model_comparison.json").read_text()).items()}
    weeks = ml.assign(week=pd.to_datetime(ml.sar_time).dt.strftime("%G-%V")).groupby("week").split.first()
    return preds, factors, weeks


LABELS = {"nora3_buoy": "NORA3, buoy cell", "nora3_patch": "NORA3, patch cell", "linear": "Linear",
          "xgboost": "XGBoost", "mlp": "MLP", "cnn_image": "CNN (ResNet-18)"}


def evaluate(cfg, out):
    import matplotlib.pyplot as plt
    d, patches, n_frames = load_patch_table(out)
    cells = json.loads((out / "nora3_cells.json").read_text())
    n_pass = len(d)
    d = d.rename(columns={"hm0": "buoy_hm0", "tm01": "buoy_tm01", "tm02": "buoy_tm02"})
    keep = (d.n_records >= 9) & ~d.flag_ship & ~d.flag_seam & d.buoy_hm0.notna() & d.n3_buoy_tmp.notna()
    counts = {"frames_with_patch": int(n_frames), "passes": int(n_pass), "ships": int(d.flag_ship.sum()),
              "seams": int(d.flag_seam.sum()), "no_buoy_or_nora3": int((~(d.n_records >= 9) | d.n3_buoy_tmp.isna()).sum())}
    d, patches = d[keep].reset_index(drop=True), patches[keep.to_numpy()]
    counts["kept"] = len(d)

    # Buoy wave power: Te from buoy Tm01 and the NORA3 spectral-shape ratio tmp/tm1 at the buoy cell
    ratio = d.n3_buoy_tmp / d.n3_buoy_tm1
    depth_b, depth_p = cells["buoy"][3], cells["patch"][3]
    d["buoy_te"] = d.buoy_tm01 * ratio
    d["P_buoy"] = finite_depth_power(d.buoy_hm0, d.buoy_te, depth_b) / 1e3
    d["P_buoy_const_ratio"] = finite_depth_power(d.buoy_hm0, d.buoy_tm01 * ratio.median(), depth_b) / 1e3
    est = {"nora3_buoy": finite_depth_power(d.n3_buoy_hs, d.n3_buoy_tmp, depth_b) / 1e3,
           "nora3_patch": finite_depth_power(d.n3_patch_hs, d.n3_patch_tmp, depth_p) / 1e3}
    preds, factors, weeks = predict_all(d, patches)
    for k, p in preds.items():
        d[f"pred_{k}"] = p
        est[k] = factors[k] * np.exp(p)
    for k, v in est.items():
        d[f"P_{k}"] = np.asarray(v)
    d["split"] = d.sar_time.dt.strftime("%G-%V").map(weeks).fillna("outside dataset weeks")
    d.drop(columns=[c for c in d.columns if d[c].dtype == object and c not in ("name", "split", "orbit_direction")]) \
        .to_parquet(out / "buoy_validation.parquet")

    res = {"site": "E39 buoy D Breisundet", "patch_position": json.loads((out / "patch_position.json").read_text()),
           "nora3_cells": cells, "counts": counts, "period": [str(d.sar_time.min()), str(d.sar_time.max())],
           "te_ratio_median": round(float(ratio.median()), 3), "correction_factors": factors,
           "split_counts": d.split.value_counts().to_dict(), "scores": {}}
    subsets = {"all": np.ones(len(d), bool), "test_weeks": (d.split == "test").to_numpy()}
    for sname, m in subsets.items():
        res["scores"][sname] = {k: kw_scores(d.P_buoy[m], d[f"P_{k}"][m]) for k in est}
        # Te sensitivity: constant ratio
        res["scores"][sname]["cnn_image_vs_buoy_const_te_ratio"] = kw_scores(d.P_buoy_const_ratio[m], d.P_cnn_image[m])
        # Agreement of the models with their own label source at the patch (as in training)
        res["scores"][sname]["models_vs_nora3_patch"] = {k: kw_scores(d.P_nora3_patch[m], d[f"P_{k}"][m]) for k in preds}
    # Hs check (NORA3 vs buoy) at the image times, for reference
    res["hs_nora3_buoy_cell_vs_buoy"] = {"bias_m": round(float((d.n3_buoy_hs - d.buoy_hm0).mean()), 2),
                                        "rmse_m": round(float(np.sqrt(((d.n3_buoy_hs - d.buoy_hm0) ** 2).mean())), 2),
                                        "r": round(float(np.corrcoef(d.n3_buoy_hs, d.buoy_hm0)[0, 1]), 3)}
    (out / "buoy_validation.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps({k: res[k] for k in ("counts", "period", "te_ratio_median", "split_counts",
                                          "hs_nora3_buoy_cell_vs_buoy")}, indent=1))
    for sname in subsets:
        print(f"--- {sname}")
        for k, s in res["scores"][sname].items():
            if k in LABELS:
                print(f"{LABELS[k]:20s} n {s['n']:4d}  R2log {s['r2_log']:.2f}  r {s['r_kWm']:.2f}  x{s['typical_error_factor']:.2f}"
                      f"  R2log-debiased {s['r2_log_debiased']:.2f}  mean ratio {s['mean_ratio']:.2f}  RMSE {s['rmse_kWm']:.1f}  SI {s['scatter_index']:.2f}")
    _figure(d, res)


def _figure(d, res):
    import matplotlib.pyplot as plt
    show = ["nora3_buoy", "nora3_patch", "xgboost", "cnn_image"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.6), constrained_layout=True)
    test = (d.split == "test").to_numpy()
    lim = (0.05, 1000)
    for ax, k in zip(axes, show):
        ax.loglog(d.P_buoy[~test], d[f"P_{k}"][~test], ".", ms=3, alpha=0.4, color="0.55", label="other weeks")
        ax.loglog(d.P_buoy[test], d[f"P_{k}"][test], ".", ms=4, alpha=0.8, color="tab:blue", label="test weeks")
        ax.plot(lim, lim, "k-", lw=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        s = res["scores"]["all"][k]
        ax.set_title(f"{LABELS[k]}\nR²(ln P) {s['r2_log']:.2f}, r {s['r_kWm']:.2f}, mean ratio {s['mean_ratio']:.2f}",
                     fontsize=10)
        ax.set_xlabel("buoy wave power [kW/m]")
        ax.set_aspect("equal")
    axes[0].set_ylabel("estimate [kW/m]")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(f"Wave power at the E39 Breisundet buoy, {len(d)} Sentinel-1 passes "
                 f"{d.sar_time.min():%b %Y} - {d.sar_time.max():%b %Y} (models never saw this site)")
    fig.savefig(FIGURES / "buoy_validation_scatter.png", dpi=150)
