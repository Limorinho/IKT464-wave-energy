"""Evaluation: full metric set for every model, with confidence intervals.

All models are scored on the same test weeks, from the predictions saved by the model scripts.
Wave power in kW/m is corrected with each model's ratio-of-means factor from the validation weeks
(see compare_models.py and ml.mean_ratio_factor).

Metrics
  log scale (what the models are trained on):  R2, RMSE of ln P, typical error factor exp(median |error|)
  kW/m (corrected):  mean ratio, bias, RMSE, scatter index (bias-corrected RMSE / mean), Pearson r, R2
  skill:  RMSE reduction against the climatology (1 - RMSE_model / RMSE_climatology), on both scales
Groups: all test patches, each region, each season, wind-sea- and swell-dominated patches
(swell share of Hs^2 < 0.5 / > 0.8), and classes of NORA3 wave height.
Uncertainty: 95% intervals from 1,000 bootstrap resamples of whole test weeks (patches within a week
are not independent), for every metric in the 'all' and per-region groups. Paired differences between
models (same resampled weeks for both) show whether one model is really better than another.

Usage:  uv run python scripts/metrics.py
Outputs
  data/processed/dataset_<name>/metrics.csv     long table: model, group, metric, value, ci_low, ci_high
  data/processed/dataset_<name>/metrics.json    the same, nested
  figures/tables/metrics_main.tex           LaTeX table (booktabs) of the main results with 95% CI
  figures/metrics_<name>.png                    R2 with CI per region, error by wave height, skill
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config
from wave_energy.ml import mean_ratio_factor

MODELS = {"climatology": "Climatology", "linear": "Linear", "xgboost": "XGBoost", "mlp": "MLP", "cnn_image": "CNN"}
REGIONS = {"south_sn2": "South (SN2)", "west_stad": "West (Stad)", "north_lofoten": "North (Lofoten)"}
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
HS_BINS = [0, 1, 2, 4, 6, 20]
HS_LABELS = ["<1 m", "1-2 m", "2-4 m", "4-6 m", ">6 m"]
N_BOOT = 1000
REPORT_TABLES = Path(__file__).resolve().parents[1] / "figures" / "tables"


def all_metrics(y_log, p_log, p_kw) -> dict:
    """Every metric for one group. y_log, p_log: ln P; p_kw: corrected prediction in kW/m."""
    y_kw = np.exp(y_log)
    e_log, e = p_log - y_log, p_kw - y_kw
    ss_log, ss_kw = np.sum((y_log - y_log.mean()) ** 2), np.sum((y_kw - y_kw.mean()) ** 2)
    return {
        "r2_log": 1 - np.sum(e_log ** 2) / ss_log, "rmse_log": np.sqrt(np.mean(e_log ** 2)),
        "error_factor": np.exp(np.median(np.abs(e_log))),
        "mean_ratio": p_kw.mean() / y_kw.mean(), "bias_kWm": e.mean(), "rmse_kWm": np.sqrt(np.mean(e ** 2)),
        "scatter_index": np.sqrt(np.mean((e - e.mean()) ** 2)) / y_kw.mean(),
        "r_kW": np.corrcoef(y_kw, p_kw)[0, 1], "r2_kW": 1 - np.sum(e ** 2) / ss_kw,
    }


def main():
    cfg = load_config()
    name = cfg["dataset"]["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    keys = ["region", "scene", "patch_id"]
    m = pd.read_parquet(root / "ml_ready.parquet")
    m["month"] = pd.to_datetime(m.sar_time).dt.month
    tr, va = m[m.split == "train"], m[m.split == "val"]
    te = m[m.split == "test"][keys + ["sar_time", "month", "logP", "nora3_hs", "nora3_hs_swell"]].copy()

    # Predictions of ln P on the test (and validation) weeks for every model
    clim = tr.groupby(["region", "month"]).logP.mean()
    look = lambda d: clim.reindex(pd.MultiIndex.from_arrays([d.region, d.month])).to_numpy()  # noqa: E731
    pred, factor = {"climatology": look(te)}, {"climatology": mean_ratio_factor(va.logP, look(va))}
    for k in list(MODELS)[1:]:
        p = te[keys].merge(pd.read_parquet(root / "predictions" / f"{k}.parquet")[keys + ["pred"]], on=keys, validate="1:1")
        v = pd.read_parquet(root / "predictions" / f"{k}_val.parquet")
        pred[k], factor[k] = p.pred.to_numpy(), mean_ratio_factor(v.logP, v.pred)

    t = pd.to_datetime(te.sar_time)
    te["week"] = (t.dt.isocalendar().year.astype(str) + "-" + t.dt.isocalendar().week.astype(str)).to_numpy()
    te["season"] = te.month.map(SEASON)
    swell = (te.nora3_hs_swell ** 2 / te.nora3_hs ** 2).to_numpy()
    te["sea_state"] = np.select([swell < 0.5, swell > 0.8], ["wind sea", "swell"], "mixed")
    te["hs_class"] = pd.cut(te.nora3_hs, HS_BINS, labels=HS_LABELS).astype(str)
    groups = {"all": np.ones(len(te), bool)}
    groups.update({f"region: {REGIONS[r]}": (te.region == r).to_numpy() for r in REGIONS})
    groups.update({f"season: {s}": (te.season == s).to_numpy() for s in ["winter", "spring", "summer", "autumn"]})
    groups.update({f"sea state: {s}": (te.sea_state == s).to_numpy() for s in ["wind sea", "swell"]})
    groups.update({f"Hs: {h}": (te.hs_class == h).to_numpy() for h in HS_LABELS})
    boot_groups = ["all"] + [g for g in groups if g.startswith("region")]

    y = te.logP.to_numpy()
    weeks = te.week.to_numpy()
    uniq = np.unique(weeks)
    week_idx = [np.where(weeks == w)[0] for w in uniq]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([week_idx[j] for j in rng.integers(0, len(uniq), len(uniq))]) for _ in range(N_BOOT)]

    rows = []
    for g, mask in groups.items():
        ref = all_metrics(y[mask], pred["climatology"][mask], factor["climatology"] * np.exp(pred["climatology"][mask]))
        for k, label in MODELS.items():
            p = pred[k]
            val = all_metrics(y[mask], p[mask], factor[k] * np.exp(p[mask]))
            val["skill_rmse_log_vs_clim"] = 1 - val["rmse_log"] / ref["rmse_log"]
            val["skill_rmse_kW_vs_clim"] = 1 - val["rmse_kWm"] / ref["rmse_kWm"]
            ci = {}
            if g in boot_groups:
                bs = []
                for idx in draws:
                    idx = idx[mask[idx]]
                    b = all_metrics(y[idx], p[idx], factor[k] * np.exp(p[idx]))
                    c = all_metrics(y[idx], pred["climatology"][idx], factor["climatology"] * np.exp(pred["climatology"][idx]))
                    b["skill_rmse_log_vs_clim"] = 1 - b["rmse_log"] / c["rmse_log"]
                    b["skill_rmse_kW_vs_clim"] = 1 - b["rmse_kWm"] / c["rmse_kWm"]
                    bs.append(b)
                bs = pd.DataFrame(bs)
                ci = {c: (bs[c].quantile(0.025), bs[c].quantile(0.975)) for c in bs}
            for metric, v in val.items():
                lo, hi = ci.get(metric, (np.nan, np.nan))
                rows.append({"model": label, "group": g, "n": int(mask.sum()), "metric": metric,
                             "value": float(v), "ci_low": float(lo), "ci_high": float(hi)})
    tab = pd.DataFrame(rows)
    tab.to_csv(root / "metrics.csv", index=False)
    nested = {}
    for r in tab.itertuples():
        nested.setdefault(r.model, {}).setdefault(r.group, {"n": r.n})[r.metric] = (
            round(r.value, 4) if np.isnan(r.ci_low) else [round(r.value, 4), round(r.ci_low, 4), round(r.ci_high, 4)])
    (root / "metrics.json").write_text(json.dumps({"correction_factors_val": {MODELS[k]: round(v, 3) for k, v in factor.items()},
                                                   "test_weeks": int(len(uniq)), "bootstrap_resamples": N_BOOT,
                                                   "results": nested}, indent=2))

    # Console summary
    wide = tab[tab.group == "all"].pivot(index="model", columns="metric", values="value").reindex(MODELS.values())
    cols = ["r2_log", "rmse_log", "error_factor", "mean_ratio", "bias_kWm", "rmse_kWm", "scatter_index", "r_kW", "r2_kW",
            "skill_rmse_log_vs_clim", "skill_rmse_kW_vs_clim"]
    print(wide[cols].round(3).to_string())
    ci = tab[(tab.group == "all") & (tab.metric.isin(["r2_log", "rmse_kWm"]))].pivot(index="model", columns="metric",
                                                                                         values=["ci_low", "ci_high"]).round(3)
    print(ci.reindex(MODELS.values()).to_string())

    # Paired differences: both models scored on the same resampled weeks
    pairs = [("cnn_image", "xgboost"), ("cnn_image", "mlp"), ("mlp", "xgboost"), ("xgboost", "linear"), ("linear", "climatology")]
    diffs = {}
    for a_, b_ in pairs:
        d = []
        for idx in draws:
            ma = all_metrics(y[idx], pred[a_][idx], factor[a_] * np.exp(pred[a_][idx]))
            mb = all_metrics(y[idx], pred[b_][idx], factor[b_] * np.exp(pred[b_][idx]))
            d.append({"r2_log": ma["r2_log"] - mb["r2_log"], "rmse_kWm": ma["rmse_kWm"] - mb["rmse_kWm"]})
        d = pd.DataFrame(d)
        ref_a = all_metrics(y, pred[a_], factor[a_] * np.exp(pred[a_]))
        ref_b = all_metrics(y, pred[b_], factor[b_] * np.exp(pred[b_]))
        diffs[f"{MODELS[a_]} - {MODELS[b_]}"] = {
            m: {"difference": round(float(ref_a[m] - ref_b[m]), 4), "ci95": [round(float(d[m].quantile(q)), 4) for q in (0.025, 0.975)],
                "share_of_resamples_a_better": round(float((d[m] > 0).mean() if m == "r2_log" else (d[m] < 0).mean()), 3)}
            for m in ("r2_log", "rmse_kWm")}
    j = json.loads((root / "metrics.json").read_text())
    j["paired_differences_all_test_patches"] = diffs
    (root / "metrics.json").write_text(json.dumps(j, indent=2))
    print(json.dumps(diffs, indent=1))

    write_latex(tab)
    figure(tab, name)


def fmt_ci(r, digits=2, scale=1.0):
    v, lo, hi = r.value * scale, r.ci_low * scale, r.ci_high * scale
    s = f"${v:.{digits}f}$"   # math mode: a leading minus is printed as a real minus sign
    return s if np.isnan(lo) else f"{s} \\scriptsize[${lo:.{digits}f}$, ${hi:.{digits}f}$]"


def write_latex(tab):
    """Main results table for the report: all test patches, with 95% CI."""
    REPORT_TABLES.mkdir(parents=True, exist_ok=True)
    spec = [("r2_log", "$R^2$ ($\\ln P$)", 2, 1), ("error_factor", "Error factor", 2, 1),
            ("rmse_kWm", "RMSE [kW/m]", 1, 1), ("bias_kWm", "Bias [kW/m]", 1, 1), ("scatter_index", "SI", 2, 1),
            ("r_kW", "$r$", 2, 1), ("skill_rmse_kW_vs_clim", "Skill [\\%]", 0, 100)]
    a = tab[tab.group == "all"].set_index(["model", "metric"])
    lines = ["% Generated by scripts/metrics.py -- do not edit by hand; rerun the script instead.",
             "\\begin{table}[htbp]", "  \\centering", "  \\small",
             "  \\caption{Results on the test weeks (all test patches). Wave power in kW/m is corrected with each model's",
             "  ratio-of-means factor. Skill is the reduction of the kW/m RMSE compared with the climatology. Brackets:",
             "  95\\% interval from 1,000 bootstrap resamples of whole test weeks.}",
             "  \\label{tab:metrics-main}",
             "  \\resizebox{\\linewidth}{!}{%",
             "  \\begin{tabular}{l" + "c" * len(spec) + "}", "    \\toprule",
             "    Model & " + " & ".join(s[1] for s in spec) + " \\\\", "    \\midrule"]
    for model in MODELS.values():
        cells = [("--" if model == "Climatology" and m.startswith("skill") else fmt_ci(a.loc[(model, m)], d, sc))
                 for m, _, d, sc in spec]
        lines.append(f"    {model} & " + " & ".join(cells) + " \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}}", "\\end{table}"]
    (REPORT_TABLES / "metrics_main.tex").write_text("\n".join(lines) + "\n")

    # Second table: R2 (ln P) per region, season and sea state, no CI (compact)
    groups = [g for g in tab.group.unique() if g != "all" and not g.startswith("Hs")]
    b = tab[tab.metric == "r2_log"].pivot(index="group", columns="model", values="value")
    n = tab[tab.metric == "r2_log"].groupby("group").n.first()
    lines = ["% Generated by scripts/metrics.py -- do not edit by hand; rerun the script instead.",
             "\\begin{table}[htbp]", "  \\centering", "  \\small",
             "  \\caption{$R^2$ of $\\ln P$ on the test weeks by region, season and sea state.}",
             "  \\label{tab:metrics-groups}",
             "  \\begin{tabular}{lr" + "c" * len(MODELS) + "}", "    \\toprule",
             "    Group & Patches & " + " & ".join(MODELS.values()) + " \\\\", "    \\midrule"]
    for g in groups:
        lines.append(f"    {g.split(': ')[1][0].upper() + g.split(': ')[1][1:]} & {n[g]:,} & " + " & ".join(f"{b.loc[g, mo]:.2f}" for mo in MODELS.values()) + " \\\\")
        if g in ("region: North (Lofoten)", "season: autumn"):
            lines.append("    \\midrule")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}"]
    (REPORT_TABLES / "metrics_groups.tex").write_text("\n".join(lines) + "\n")


def figure(tab, name):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.2))
    models = [m for m in MODELS.values() if m != "Climatology"]
    groups = ["all"] + [f"region: {r}" for r in REGIONS.values()]
    ax = axs[0]
    x = np.arange(len(groups))
    w = 0.8 / len(models)
    for i, mo in enumerate(models):
        s = tab[(tab.model == mo) & (tab.metric == "r2_log")].set_index("group").loc[groups]
        ax.errorbar(x + (i - (len(models) - 1) / 2) * w, s.value, yerr=[s.value - s.ci_low, s.ci_high - s.value],
                    fmt="o", capsize=3, label=mo)
    ax.set_xticks(x, ["all"] + [g.split(": ")[1].replace(" (", "\n(") for g in groups[1:]])
    ax.set(ylabel="R² of ln P (95% interval)", title="R² with 95% intervals (bootstrap over test weeks)", ylim=(0.2, 0.95))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax = axs[1]
    for mo in models:
        s = tab[(tab.model == mo) & (tab.metric == "error_factor")].set_index("group").loc[[f"Hs: {h}" for h in HS_LABELS]]
        ax.plot(HS_LABELS, s.value, "o-", label=mo)
    ax.set(xlabel="NORA3 wave height class", ylabel="typical error factor", title="Error by wave height\n(lower is better)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax = axs[2]
    s = tab[(tab.group == "all") & (tab.metric == "skill_rmse_kW_vs_clim") & (tab.model != "Climatology")].set_index("model").loc[models]
    ax.bar(models, 100 * s.value, yerr=[100 * (s.value - s.ci_low), 100 * (s.ci_high - s.value)], capsize=4, color="#1e78c8")
    for i, v in enumerate(s.value):
        ax.text(i, 100 * v + 2, f"{100 * v:.0f}%", ha="center")
    ax.set(ylabel="RMSE reduction vs climatology [%]", title="Skill: error in kW/m compared with\nknowing only the region and month",
           ylim=(0, 80))
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Metrics on the test weeks, dataset {name}", fontsize=12)
    fig.tight_layout()
    out = FIGURES / f"metrics_{name}.png"
    fig.savefig(out, dpi=130)
    print("saved", out)


if __name__ == "__main__":
    main()
