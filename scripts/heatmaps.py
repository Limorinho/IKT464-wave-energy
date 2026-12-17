"""Heatmaps: Hs-Te joint occurrence (wave resource) and feature/label correlations (ML).

1) Joint occurrence of significant wave height Hs and energy period Te at each
   region, from hourly NORA3 2020-2025: percentage of time in each (Hs, Te) bin,
   with lines of equal wave power (deep water, P = 0.49 Hs^2 Te kW/m) and the
   share of the total energy delivered by each bin. Standard in wave-resource
   assessments and used to match wave energy converters (power matrices).
2) Correlation matrix (Spearman) between Sentinel-1 patch features and NORA3
   labels, for the ML part.

Usage:  uv run python scripts/heatmaps.py
Outputs: figures/heatmap_hs_te_<years>.png, figures/heatmap_correlation_<name>.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config
from wave_energy.wave_power import deep_water_power

HS_BINS = np.arange(0, 12.5, 0.5)
TE_BINS = np.arange(2, 18.5, 1.0)


def hs_te(cfg):
    start, end = pd.Timestamp(cfg["dataset"]["start"]), pd.Timestamp(cfg["dataset"]["end"])
    tag = f"{start:%Y}_{end:%Y}"
    h = pd.read_parquet(DATA_PROCESSED / f"nora3_regions_hourly_{tag}.parquet").dropna(subset=["hs", "tmp"])
    regions = ["south_sn2", "west_stad", "north_lofoten"]
    labels = {r: cfg["regions"][r]["description"].split(",")[0] for r in regions}
    fig, axs = plt.subplots(2, 3, figsize=(18, 10.5), sharex=True, sharey=True)
    te_c = (TE_BINS[:-1] + TE_BINS[1:]) / 2
    hs_c = (HS_BINS[:-1] + HS_BINS[1:]) / 2
    TE, HS = np.meshgrid(te_c, hs_c)
    p_grid = deep_water_power(HS, TE) / 1e3
    for k, r in enumerate(regions):
        s = h[h.region == r]
        occ, _, _ = np.histogram2d(s.hs, s.tmp, bins=[HS_BINS, TE_BINS])
        occ_pct = 100 * occ / occ.sum()
        energy = occ * p_grid
        energy_pct = 100 * energy / energy.sum()
        for row, (data, title, cmap) in enumerate([(occ_pct, "share of time [%]", "Blues"),
                                                  (energy_pct, "share of total wave energy [%]", "Oranges")]):
            ax = axs[row, k]
            m = np.ma.masked_where(data <= 0, data)
            im = ax.pcolormesh(TE_BINS, HS_BINS, m, cmap=cmap, shading="flat")
            cs = ax.contour(te_c, hs_c, p_grid, levels=[10, 25, 50, 100, 200, 400], colors="grey", linewidths=0.7)
            ax.clabel(cs, fmt="%d kW/m", fontsize=7)
            for i in range(len(hs_c)):
                for j in range(len(te_c)):
                    if data[i, j] >= 1:
                        ax.text(te_c[j], hs_c[i], f"{data[i, j]:.0f}", ha="center", va="center", fontsize=6)
            fig.colorbar(im, ax=ax, label=title, shrink=0.85)
            ax.set_ylim(0, 10)
            ax.set_xlim(2, 16)
            if row == 0:
                mean_p = deep_water_power(s.hs, s.tmp).mean() / 1e3
                ax.set_title(f"{labels[r]}\n{len(s):,} hours, mean deep-water power {mean_p:.0f} kW/m")
            if row == 1:
                ax.set_xlabel("energy period Te [s]")
            if k == 0:
                ax.set_ylabel("significant wave height Hs [m]")
    fig.suptitle(f"Joint occurrence of Hs and Te (NORA3, hourly, {start:%Y}–{end:%Y}): top = how often, "
                 "bottom = where the energy comes from; grey lines = equal wave power (deep water)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = FIGURES / f"heatmap_hs_te_{tag}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("saved", out)


def correlation(cfg):
    name = cfg["dataset"]["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    d = pd.read_parquet(root / "features.parquet")
    # Same patches as the models: drop every artefact the EDA stage marked for exclusion
    # (ships/platforms, sub-swath seams, repeated frames), as make_ml_ready.py does.
    keys = ["region", "scene", "patch_id"]
    qc = pd.read_parquet(root / "qc.parquet")[keys + ["exclude"]]
    d = d.merge(qc, on=keys, how="left", validate="1:1")
    d = d[d.exclude.eq(False)]
    feats = {"VV mean": "vv_db_linmean", "VV std": "vv_db_std", "VV texture": "vv_nvar",
             "VH mean": "vh_db_linmean", "VH std": "vh_db_std", "VH texture": "vh_nvar",
             "VH - VV": "vh_minus_vv_db", "incidence": "incidence_deg",
             "VV spectrum 100-200 m": "vv_spec_100_200m", "VV spectrum 200-400 m": "vv_spec_200_400m",
             "VV spectrum 400-800 m": "vv_spec_400_800m", "VH noise-floor share": "vh_floor_frac"}
    targets = {"wave power": "P_finite_kWm", "Hs": "nora3_hs", "Te": "nora3_tmp", "swell Hs": "nora3_hs_swell",
               "wind-sea Hs": "nora3_hs_sea", "wind speed": "nora3_ff"}
    c = d[list(feats.values()) + list(targets.values())].corr(method="spearman")
    c = c.loc[list(feats.values()), list(targets.values())]
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(c.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels(list(targets), rotation=30, ha="right")
    ax.set_yticks(range(len(feats)))
    ax.set_yticklabels(list(feats))
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            v = c.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Spearman correlation")
    ax.set_title(f"Sentinel-1 patch features vs NORA3 labels ({len(d):,} patches, artefacts removed)", fontsize=10)
    fig.tight_layout()
    out = FIGURES / f"heatmap_correlation_{name}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print("saved", out)


def main():
    cfg = load_config()
    hs_te(cfg)
    correlation(cfg)


if __name__ == "__main__":
    main()
