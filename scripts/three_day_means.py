"""Evaluation: 3-day mean wave power from the satellite estimates against NORA3.

Sentinel-1 sees each region every one to three days, so the satellite gives a 3-day mean, not an
hourly series. This script compares 3-day means on the TEST weeks only (the models never saw them).

3-day windows: each ISO test week is split into Monday-Wednesday and Thursday-Saturday (Sundays are
left out, so every window is exactly 72 hours and lies inside one test week).

For each region and window:
  sat_model   mean of the corrected model estimates (kW/m) over all patches and overpasses in the window
  sat_nora3   mean of NORA3 at the same patches and overpass times (what the satellite "should" give)
  nora3_full  mean of the hourly NORA3 series at the region centre over the full 72 hours

Three comparisons separate the two error sources:
  sampling    sat_nora3 vs nora3_full   error from seeing the sea only at the overpass times
  model       sat_model vs sat_nora3    error of the model itself
  total       sat_model vs nora3_full   what a satellite-only 3-day estimate gives

Model predictions in kW/m are corrected with the ratio-of-means factor estimated on the validation
weeks (see compare_models.py). Seasonal means per region are compared as well.

Usage:  uv run python scripts/three_day_means.py
Outputs: data/processed/dataset_<name>/three_day_means.json, three_day_means.parquet,
         figures/three_day_means_<name>.png
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config
from wave_energy.ml import mean_ratio_factor

MODELS = {"linear": "Linear", "xgboost": "XGBoost", "mlp": "MLP", "cnn_image": "CNN"}
REGION_LABEL = {"south_sn2": "South (SN2)", "west_stad": "West (Stad)", "north_lofoten": "North (Lofoten)"}
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
          6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}


def window_start(t: pd.Series) -> pd.Series:
    """Start of the 3-day window (Mon or Thu 00:00); NaT on Sundays."""
    day = t.dt.normalize()
    dow = t.dt.dayofweek
    start = day - pd.to_timedelta(np.where(dow < 3, dow, dow - 3), unit="D")
    return start.where(dow < 6)


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"n_windows": int(len(y)), "mean_ref_kWm": round(float(y.mean()), 1), "mean_ratio": round(float(p.mean() / y.mean()), 3),
            "bias_kWm": round(float(e.mean()), 2), "rmse_kWm": round(float(np.sqrt(np.mean(e ** 2))), 1),
            "scatter_index": round(float(np.sqrt(np.mean((e - e.mean()) ** 2)) / y.mean()), 3),
            "r": round(float(np.corrcoef(y, p)[0, 1]), 3),
            "r2": round(float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), 3)}


def main():
    cfg = load_config()
    name = cfg["dataset"]["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    start, end = pd.Timestamp(cfg["dataset"]["start"]), pd.Timestamp(cfg["dataset"]["end"])
    keys = ["region", "scene", "patch_id"]

    # Corrected model estimates (kW/m) for every test patch
    test = pd.read_parquet(root / "ml_ready.parquet").query("split == 'test'")[keys + ["sar_time", "P_finite_kWm"]]
    factors = {}
    for k in MODELS:
        p = pd.read_parquet(root / "predictions" / f"{k}.parquet")
        v = pd.read_parquet(root / "predictions" / f"{k}_val.parquet")
        factors[k] = mean_ratio_factor(v.logP, v.pred)
        test = test.merge(p[keys + ["pred"]].rename(columns={"pred": k}), on=keys, validate="1:1")
        test[k] = factors[k] * np.exp(test[k])
    test["sar_time"] = pd.to_datetime(test.sar_time)
    test["win"] = window_start(test.sar_time)
    sundays = int(test.win.isna().sum())
    test = test.dropna(subset=["win"])

    # Satellite 3-day means (all patches and overpasses in the window)
    agg = {"sat_nora3": ("P_finite_kWm", "mean"), "overpasses": ("scene", "nunique"), "patches": ("scene", "size")}
    agg.update({f"sat_{k}": (k, "mean") for k in MODELS})
    w = test.groupby(["region", "win"]).agg(**agg).reset_index()

    # Full NORA3 hourly mean over the same 72 h at the region centre
    h = pd.read_parquet(DATA_PROCESSED / f"nora3_regions_hourly_{start:%Y}_{end:%Y}.parquet")
    h["time"] = pd.to_datetime(h.time)
    h["win"] = window_start(h.time)
    full = h.dropna(subset=["win"]).groupby(["region", "win"]).agg(nora3_full=("P_finite_kWm", "mean"),
                                                                    hours=("P_finite_kWm", "size")).reset_index()
    w = w.merge(full, on=["region", "win"], validate="1:1")
    assert (w.hours == 72).all(), "every window must have 72 NORA3 hours"
    w["season"] = w.win.dt.month.map(SEASON)
    w.to_parquet(root / "three_day_means.parquet")

    res = {"windows": int(len(w)), "test_patches_on_sundays_left_out": sundays,
           "correction_factors_val": {k: round(v, 3) for k, v in factors.items()},
           "overpasses_per_window_median": {r: float(g.overpasses.median()) for r, g in w.groupby("region")},
           "sampling_nora3_at_overpasses_vs_full": {}, "model_vs_nora3_at_overpasses": {}, "total_model_vs_full": {}}
    for r, g in list(w.groupby("region")) + [("all", w)]:
        res["sampling_nora3_at_overpasses_vs_full"][r] = metrics(g.nora3_full, g.sat_nora3)
        res["model_vs_nora3_at_overpasses"][r] = {MODELS[k]: metrics(g.sat_nora3, g[f"sat_{k}"]) for k in MODELS}
        res["total_model_vs_full"][r] = {MODELS[k]: metrics(g.nora3_full, g[f"sat_{k}"]) for k in MODELS}
    seas = w.groupby(["region", "season"]).agg(nora3_full=("nora3_full", "mean"), sat_nora3=("sat_nora3", "mean"),
                                               sat_cnn=("sat_cnn_image", "mean"), windows=("win", "size")).round(1)
    res["seasonal_means_kWm"] = {f"{r}/{s}": row.to_dict() for (r, s), row in seas.iterrows()}
    (root / "three_day_means.json").write_text(json.dumps(res, indent=2, default=str))

    # Print summary
    rows = []
    for r in list(REGION_LABEL) + ["all"]:
        s = res["sampling_nora3_at_overpasses_vs_full"][r]
        for k in MODELS:
            mo, to = res["model_vs_nora3_at_overpasses"][r][MODELS[k]], res["total_model_vs_full"][r][MODELS[k]]
            rows.append({"region": r, "model": MODELS[k], "sampling r": s["r"], "sampling SI": s["scatter_index"],
                         "model r": mo["r"], "model SI": mo["scatter_index"], "total r": to["r"], "total SI": to["scatter_index"],
                         "total ratio": to["mean_ratio"], "total R2": to["r2"]})
    print(f"{len(w)} windows; overpasses per window (median): {res['overpasses_per_window_median']}")
    print(pd.DataFrame(rows).to_string(index=False))
    print(seas.to_string())

    # Figure: example winter series, scatter, error decomposition
    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.35, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    reg = "west_stad"
    g = w[w.region == reg].sort_values("win")
    winter = g[(g.win >= "2021-10-01") & (g.win < "2022-04-01")]
    t0, t1 = winter.win.min() - pd.Timedelta(days=2), winter.win.max() + pd.Timedelta(days=5)
    hh = h[(h.region == reg) & (h.time.between(t0, t1))]
    ax.plot(hh.time, hh.P_finite_kWm, color="#c9cdd1", lw=0.8, label="NORA3 hourly")
    for _, row in winter.iterrows():
        x = [row.win, row.win + pd.Timedelta(days=3)]
        ax.plot(x, [row.nora3_full] * 2, color="k", lw=2.2)
        ax.plot(x, [row.sat_cnn_image] * 2, color="#1e78c8", lw=2.2)
    ax.plot([], [], color="k", lw=2.2, label="NORA3 3-day mean (all 72 h)")
    ax.plot([], [], color="#1e78c8", lw=2.2, label="satellite 3-day mean (CNN, corrected)")
    ax.set(ylabel="wave power [kW/m]", title=f"{REGION_LABEL[reg]}, test weeks in winter 2021/22: satellite 3-day means against NORA3",
           xlim=(t0, t1))
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[1, 0])
    for r, c in zip(REGION_LABEL, ["#e8a33d", "#3a9fc4", "#7fb446"]):
        gg = w[w.region == r]
        ax.scatter(gg.nora3_full, gg.sat_cnn_image, s=10, alpha=0.6, color=c, label=REGION_LABEL[r])
    lim = [0.5, 600]
    ax.plot(lim, lim, "k--", lw=0.8)
    t = res["total_model_vs_full"]["all"]["CNN"]
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="NORA3 3-day mean [kW/m]", ylabel="satellite 3-day mean, CNN [kW/m]",
           title=f"All 3-day windows on test weeks (n = {len(w)})\nr = {t['r']}, scatter index = {t['scatter_index']}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    ax = fig.add_subplot(gs[1, 1])
    regs = list(REGION_LABEL) + ["all"]
    x = np.arange(len(regs))
    vals = [[res["sampling_nora3_at_overpasses_vs_full"][r]["scatter_index"] for r in regs],
            [res["model_vs_nora3_at_overpasses"][r]["CNN"]["scatter_index"] for r in regs],
            [res["total_model_vs_full"][r]["CNN"]["scatter_index"] for r in regs]]
    for j, (v, lab, c) in enumerate(zip(vals, ["sampling only (NORA3 at overpasses)", "model only (CNN vs NORA3 at overpasses)",
                                                "total (CNN vs full NORA3)"], ["#8c9399", "#7fb446", "#1e78c8"])):
        ax.bar(x + (j - 1) * 0.27, v, 0.27, color=c, label=lab)
    ax.set_xticks(x, [REGION_LABEL.get(r, "All regions").replace(" (", "\n(") for r in regs], fontsize=8)
    ax.set(ylabel="scatter index of 3-day means", title="Where the 3-day error comes from")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax = fig.add_subplot(gs[1, 2])
    order = ["winter", "spring", "summer", "autumn"]
    for i, r in enumerate(REGION_LABEL):
        s = seas.loc[r].reindex(order)
        xx = np.arange(4) + (i - 1) * 0.27
        ax.bar(xx, s.nora3_full, 0.25, color="#d9dcdf", edgecolor="k", lw=0.5)
        ax.scatter(xx, s.sat_cnn, color=["#e8a33d", "#3a9fc4", "#7fb446"][i], zorder=3, s=30, label=REGION_LABEL[r])
    ax.set_xticks(range(4), order)
    ax.set(ylabel="mean wave power [kW/m]", title="Seasonal means on test weeks\n(bars: NORA3 full; dots: satellite CNN)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"3-day mean wave power: satellite estimates against NORA3 (test weeks only, {len(w)} windows)", fontsize=12)
    out = FIGURES / f"three_day_means_{name}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
