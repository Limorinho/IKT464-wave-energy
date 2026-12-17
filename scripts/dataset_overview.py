"""Overview figures and tables of the Sentinel-1 + NORA3 dataset (for showing the dataset).

Usage:  uv run python scripts/dataset_overview.py

Outputs
  data/processed/dataset_<name>/index.parquet      all rows incl. split column
  data/processed/dataset_<name>/summary.csv        counts and label stats per region and split
  figures/dataset_<name>_counts.png                patches per region and month, by split
  figures/dataset_<name>_labels.png                label distributions per region
  figures/dataset_<name>_examples.png              example VV/VH patches across the Hs range
  figures/dataset_<name>_relations.png             patch-mean VV/VH vs NORA3 wind and Hs
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy import dataset
from wave_energy.config import DATA_PROCESSED, FIGURES, load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("dataset_overview")

REGION_ORDER = ["south_sn2", "west_stad", "north_lofoten"]


def main():
    cfg = load_config()
    ds_cfg = cfg["dataset"]
    name = ds_cfg["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    idx = dataset.load_index(ds_cfg)
    idx["split"] = dataset.assign_split(idx)
    idx.to_parquet(root / "index.parquet")
    ok = idx[idx.status == "ok"].copy()
    regions = [r for r in REGION_ORDER if r in set(ok.region)] + sorted(set(ok.region) - set(REGION_ORDER))
    labels = {r: cfg["regions"][r]["description"].split(",")[0] for r in regions}

    # --- Summary table ---
    g = ok.groupby(["region", "split"])
    summary = g.agg(patches=("patch_id", "size"), scenes=("scene", "nunique"),
                    hs_mean=("nora3_hs", "mean"), hs_max=("nora3_hs", "max"),
                    te_mean=("nora3_tmp", "mean"), P_mean_kWm=("P_finite_kWm", "mean"),
                    P_median_kWm=("P_finite_kWm", "median"), wind_mean=("nora3_ff", "mean")).round(2)
    skipped = idx[idx.status != "ok"].groupby("region").size().rename("skipped_patches")
    summary.to_csv(root / "summary.csv")
    print(summary.to_string())
    print("\nskipped patches per region (outside swath / no-data):", skipped.to_dict())
    print("scenes searched:", idx.groupby("region").scene.nunique().to_dict(),
          " total ok patches:", len(ok))

    # --- Counts per month and split ---
    ok["month"] = pd.to_datetime(ok.sar_time).dt.month
    fig, axs = plt.subplots(1, len(regions), figsize=(5 * len(regions), 3.8), sharey=True)
    axs = np.atleast_1d(axs)
    colors = {"train": "C0", "val": "C1", "test": "C2"}
    for ax, r in zip(axs, regions):
        t = ok[ok.region == r].groupby(["month", "split"]).size().unstack(fill_value=0).reindex(range(1, 13), fill_value=0)
        bottom = np.zeros(12)
        for sp in ["train", "val", "test"]:
            if sp in t:
                ax.bar(t.index, t[sp], bottom=bottom, color=colors[sp], label=sp)
                bottom += t[sp].values
        ax.set_title(f"{labels[r]}: {int(bottom.sum())} patches")
        ax.set_xticks(range(1, 13))
        ax.set_xlabel("month")
    axs[0].set_ylabel("patches")
    axs[0].legend()
    fig.suptitle(f"Dataset {name}: Sentinel-1 VV+VH patches with NORA3 labels, {ds_cfg['start']} to {ds_cfg['end']}")
    fig.tight_layout()
    fig.savefig(FIGURES / f"dataset_{name}_counts.png", dpi=130)
    plt.close(fig)

    # --- Label distributions ---
    cols = [("nora3_hs", "Hs [m]", False), ("nora3_tmp", "Te [s]", False), ("P_finite_kWm", "Wave power [kW/m]", True),
            ("nora3_ff", "10 m wind [m/s]", False), ("wave_to_track_deg", "wave-to-track angle [deg]", False),
            ("incidence_deg", "incidence [deg]", False)]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (c, lab, logx) in zip(axs.ravel(), cols):
        data = [ok.loc[ok.region == r, c].dropna() for r in regions]
        if logx:
            bins = np.logspace(np.log10(max(ok[c].min(), 0.01)), np.log10(ok[c].max()), 30)
            ax.set_xscale("log")
        else:
            bins = 30
        ax.hist(data, bins=bins, label=[labels[r] for r in regions], histtype="step", lw=1.5)
        ax.set_xlabel(lab)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Label and geometry distributions per region (NORA3 interpolated to the SAR time)")
    fig.tight_layout()
    fig.savefig(FIGURES / f"dataset_{name}_labels.png", dpi=130)
    plt.close(fig)

    # --- Example patches across the Hs range ---
    qs = [0.05, 0.5, 0.95, 1.0]
    fig, axs = plt.subplots(2 * len(regions), len(qs), figsize=(3.2 * len(qs), 3.3 * 2 * len(regions)))
    for i, r in enumerate(regions):
        sub = ok[ok.region == r].sort_values("nora3_hs").reset_index(drop=True)
        for j, q in enumerate(qs):
            row = sub.iloc[min(int(q * (len(sub) - 1)), len(sub) - 1)]
            patch = np.load(row.npz_path)["patches"][int(row.npz_index)].astype(np.float32)
            for k, (ch, vmin, vmax) in enumerate([(0, -28, -2), (1, -38, -15)]):
                ax = axs[2 * i + k, j]
                ax.imshow(patch[ch], cmap="gray", vmin=vmin, vmax=vmax)
                ax.set_xticks([])
                ax.set_yticks([])
                if k == 0:
                    ax.set_title(f"{labels[r]} {pd.Timestamp(row.sar_time):%Y-%m-%d %H:%M}\n"
                                 f"Hs {row.nora3_hs:.1f} m, Te {row.nora3_tmp:.1f} s, P {row.P_finite_kWm:.0f} kW/m\n"
                                 f"wind {row.nora3_ff:.0f} m/s", fontsize=8)
                if j == 0:
                    ax.set_ylabel(["VV [dB]", "VH [dB]"][k])
    fig.suptitle("Example 5.12 km patches (VV top, VH bottom) at the 5th, 50th, 95th and 100th Hs percentile per region",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(FIGURES / f"dataset_{name}_examples.png", dpi=110)
    plt.close(fig)

    # --- First relationships (sanity, not a model) ---
    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    for r, m in zip(regions, "osd^"):
        s = ok[ok.region == r]
        for ax, (x, y) in zip(axs.ravel(), [("nora3_ff", "vv_db_mean"), ("nora3_hs", "vv_db_mean"),
                                            ("nora3_ff", "vh_db_mean"), ("nora3_hs", "vh_db_mean")]):
            ax.scatter(s[x], s[y], s=8, marker=m, alpha=0.5, label=labels[r])
    for ax, (x, y) in zip(axs.ravel(), [("nora3_ff", "vv_db_mean"), ("nora3_hs", "vv_db_mean"),
                                        ("nora3_ff", "vh_db_mean"), ("nora3_hs", "vh_db_mean")]):
        rr = ok[[x, y]].dropna().corr().iloc[0, 1]
        ax.set(xlabel={"nora3_ff": "NORA3 10 m wind [m/s]", "nora3_hs": "NORA3 Hs [m]"}[x],
               ylabel=f"patch-mean {y[:2].upper()} [dB]", title=f"r = {rr:.2f} (all regions)")
    axs[0, 0].legend()
    fig.suptitle("Patch-mean backscatter vs NORA3 wind and wave height (not incidence-corrected)")
    fig.tight_layout()
    fig.savefig(FIGURES / f"dataset_{name}_relations.png", dpi=130)
    plt.close(fig)
    log.info("Saved figures/dataset_%s_{counts,labels,examples,relations}.png", name)


if __name__ == "__main__":
    main()
