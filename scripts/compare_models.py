"""Evaluation stage: score every model on the same test weeks, in the same way.

Reads the test predictions saved by the model scripts (data/processed/dataset_<name>/predictions/)
and adds the climatology reference (training mean of ln P per region and calendar month).
Scores: R2, RMSE and bias of ln P, typical error factor; overall, per region, and for
wind-sea-dominated (swell share of Hs^2 < 0.5) and swell-dominated (> 0.8) patches.

Wave power in kW/m: the models predict ln P, and exp(prediction) underestimates the mean wave power
(retransformation bias). Each model's kW/m predictions are multiplied by a correction factor
estimated on the VALIDATION weeks: the ratio of means sum(P)/sum(exp(prediction))
(ml.mean_ratio_factor, main) and, for comparison, the smearing estimate of Duan (1983)
(ml.smearing_factor). kW/m metrics (mean ratio, bias, RMSE, scatter index, correlation, R2) are
reported before and after the correction.
Output figure 2: figures/bias_correction_<name>.png

Usage:  uv run python scripts/compare_models.py
Outputs: data/processed/dataset_<name>/model_comparison.json, figures/model_comparison_<name>.png
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config
from wave_energy.ml import mean_ratio_factor, r2, scores, smearing_factor

ORDER = [("climatology", "Climatology (no image)"), ("linear", "Linear, 3 averages"), ("xgboost", "XGBoost, 20 features"),
         ("mlp", "MLP, 20 features"), ("cnn_image", "CNN (ResNet-18), image"), ("cnn_context", "CNN + context")]
REGION_LABEL = {"south_sn2": "South (SN2)", "west_stad": "West (Stad)", "north_lofoten": "North (Lofoten)"}
SEASONS = {"winter (DJF)": [12, 1, 2], "spring (MAM)": [3, 4, 5], "summer (JJA)": [6, 7, 8], "autumn (SON)": [9, 10, 11]}


def kw_scores(y, p) -> dict:
    """Metrics on wave power in kW/m (not the log)."""
    e = p - y
    return {"mean_true_kWm": round(float(y.mean()), 1), "mean_pred_kWm": round(float(p.mean()), 1),
            "mean_ratio": round(float(p.mean() / y.mean()), 3), "bias_kWm": round(float(e.mean()), 2),
            "rmse_kWm": round(float(np.sqrt(np.mean(e ** 2))), 1),
            "scatter_index": round(float(np.sqrt(np.mean((e - e.mean()) ** 2)) / y.mean()), 3),
            "r": round(float(np.corrcoef(y, p)[0, 1]), 3), "r2": round(r2(y, p), 3)}


def bias_figure(res, preds, name):
    """Mean predicted / mean NORA3 wave power, before and after the correction, per model and region."""
    keys = [k for k in res if k != "climatology"]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    ax = axs[0]
    x = np.arange(len(keys))
    ax.bar(x - 0.27, [res[k]["kW_uncorrected"]["mean_ratio"] for k in keys], 0.27, color="#8c9399", label="exp(prediction)")
    ax.bar(x, [res[k]["kW_corrected_smearing"]["mean_ratio"] for k in keys], 0.27, color="#e8a33d",
           label="× smearing factor (Duan 1983)")
    ax.bar(x + 0.27, [res[k]["kW_corrected"]["mean_ratio"] for k in keys], 0.27, color="#1e78c8", label="× ratio of means (used)")
    for i, k in enumerate(keys):
        ax.text(i + 0.27, res[k]["kW_corrected"]["mean_ratio"] + 0.01, f"×{res[k]['correction_factor_val']:.2f}", ha="center", fontsize=8)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(x, [res[k]["label"].replace(", ", "\n") for k in keys], fontsize=8)
    ax.set(ylabel="mean predicted / mean NORA3 wave power", ylim=(0.6, 1.15),
           title="Mean wave power on the test weeks\n(factor estimated on the validation weeks)")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    ax = axs[1]
    best = max(keys, key=lambda k: res[k]["test"]["r2"])
    d = preds[best]
    regs = list(REGION_LABEL)
    for j, (col, lab, c) in enumerate([("kw_raw", "exp(prediction)", "#8c9399"), ("kw_cor", "corrected", "#1e78c8")]):
        ratios = [d.loc[d.region == g, col].mean() / np.exp(d.loc[d.region == g, "logP"]).mean() for g in regs]
        ax.bar(np.arange(3) + (j - 0.5) * 0.4, ratios, 0.4, color=c, label=lab)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(range(3), [REGION_LABEL[g] for g in regs])
    ax.set(ylim=(0.6, 1.15), ylabel="mean predicted / mean NORA3", title=f"Per region, {res[best]['label']}")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / f"bias_correction_{name}.png", dpi=130)


def main():
    cfg = load_config()
    name = cfg["dataset"]["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    m = pd.read_parquet(root / "ml_ready.parquet")
    m["month"] = pd.to_datetime(m.sar_time).dt.month
    tr, va, te = m[m.split == "train"], m[m.split == "val"].copy(), m[m.split == "test"].copy()
    clim = tr.groupby(["region", "month"]).logP.mean()
    for x in (va, te):
        x["pred"] = clim.reindex(pd.MultiIndex.from_arrays([x.region, x.month])).to_numpy()
    preds, vals = {"climatology": te}, {"climatology": va}
    keys = ["region", "scene", "patch_id"]
    for key, _ in ORDER[1:]:
        f = root / "predictions" / f"{key}.parquet"
        if f.exists():
            p = pd.read_parquet(f)[keys + ["pred"]]
            preds[key] = te.drop(columns="pred").merge(p, on=keys, how="inner", validate="1:1")
            pv = pd.read_parquet(root / "predictions" / f"{key}_val.parquet")[keys + ["pred"]]
            vals[key] = va.drop(columns="pred").merge(pv, on=keys, how="inner", validate="1:1")
    swell = lambda d: (d.nora3_hs_swell ** 2 / d.nora3_hs ** 2)  # noqa: E731
    res = {}
    for key, label in ORDER:
        if key not in preds:
            continue
        d = preds[key]
        r = {"label": label, "test": scores(d.logP, d.pred),
             "by_region": {g: scores(x.logP, x.pred) for g, x in d.groupby("region")},
             "wind_sea_dominated": scores(d.logP[swell(d) < 0.5], d.pred[swell(d) < 0.5]),
             "swell_dominated": scores(d.logP[swell(d) > 0.8], d.pred[swell(d) > 0.8])}
        k = mean_ratio_factor(vals[key].logP, vals[key].pred)
        k_duan = smearing_factor(vals[key].logP, vals[key].pred)
        y_kw = np.exp(d.logP.to_numpy())
        raw, cor = np.exp(d.pred.to_numpy()), k * np.exp(d.pred.to_numpy())
        r["correction_factor_val"], r["smearing_factor_val"] = round(k, 3), round(k_duan, 3)
        r["kW_uncorrected"], r["kW_corrected"] = kw_scores(y_kw, raw), kw_scores(y_kw, cor)
        r["kW_corrected_smearing"] = kw_scores(y_kw, k_duan * raw)
        r["kW_corrected_by_region"] = {g: kw_scores(y_kw[mm], cor[mm]) for g in REGION_LABEL
                                       for mm in [(d.region == g).to_numpy()]}
        r["kW_corrected_by_season"] = {s: kw_scores(y_kw[mm], cor[mm]) for s, months in SEASONS.items()
                                       for mm in [d.month.isin(months).to_numpy()]}
        d["kw_raw"], d["kw_cor"] = raw, cor
        res[key] = r
    (root / "model_comparison.json").write_text(json.dumps(res, indent=2))
    rows = [{"model": r["label"], "R2": r["test"]["r2"], "error factor": r["test"]["typical_error_factor"],
             **{REGION_LABEL[g]: r["by_region"][g]["r2"] for g in REGION_LABEL},
             "wind sea": r["wind_sea_dominated"]["r2"], "swell": r["swell_dominated"]["r2"]} for r in res.values()]
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    kw = pd.DataFrame([{"model": r["label"], "factor": r["correction_factor_val"],
                        "mean ratio before": r["kW_uncorrected"]["mean_ratio"], "after": r["kW_corrected"]["mean_ratio"],
                        "(smearing)": r["kW_corrected_smearing"]["mean_ratio"],
                        "bias kW/m": r["kW_corrected"]["bias_kWm"], "RMSE kW/m": r["kW_corrected"]["rmse_kWm"],
                        "SI": r["kW_corrected"]["scatter_index"], "r": r["kW_corrected"]["r"], "R2 kW": r["kW_corrected"]["r2"]}
                       for r in res.values()])
    print(kw.to_string(index=False))
    bias_figure(res, preds, name)

    fig, axs = plt.subplots(1, 2, figsize=(16, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    cols = ["R2"] + list(REGION_LABEL.values()) + ["wind sea", "swell"]
    x = np.arange(len(cols))
    w = 0.8 / len(table)
    for i, r in table.iterrows():
        ax.bar(x + (i - (len(table) - 1) / 2) * w, [r[c] for c in cols], width=w, label=r["model"])
    ax.set_xticks(x, ["all test\npatches"] + [c.replace(" (", "\n(") for c in cols[1:4]] + ["wind-sea\ndominated", "swell\ndominated"])
    ax.set(ylabel="R² of ln(wave power), test weeks", ylim=(0, 1), title="All models on the same test weeks")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=0.3)
    best = max((k for k in res if k != "climatology"), key=lambda k: res[k]["test"]["r2"])
    d = preds[best]
    ax = axs[1]
    lim = [0.03, 2000]
    ax.scatter(np.exp(d.logP), np.exp(d.pred), s=3, alpha=0.25)
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="NORA3 wave power [kW/m]", ylabel="estimated [kW/m]",
           title=f"Best model: {res[best]['label']}\nR² = {res[best]['test']['r2']:.3f}, "
                 f"typical error ×{res[best]['test']['typical_error_factor']}")
    ax.grid(alpha=0.3, which="both")
    fig.suptitle(f"Model comparison, dataset {name}: {len(te):,} test patches from weeks not used in training", fontsize=11)
    fig.tight_layout()
    out = FIGURES / f"model_comparison_{name}.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
