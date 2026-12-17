"""EDA figure: radar brightness against NORA3 wind for every patch, outliers coloured by type.

Grey: normal patches. Blue: unusual brightness for the wind, but natural (kept).
Red: ships/platforms (removed). Orange: sub-swath seams (removed).
Repeated frames are not shown (they are copies of other patches).

Usage:  uv run python scripts/eda_outlier_scatter.py   (after scripts/eda_outliers.py)
Output: figures/eda_outlier_scatter_<name>.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config


def main():
    cfg = load_config()
    name = cfg["dataset"]["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    d = pd.read_parquet(root / "features.parquet").join(
        pd.read_parquet(root / "qc.parquet")[["physics_outlier", "ship", "seam", "repeated_frame"]])
    d = d[~d.repeated_frame]
    natural = d.physics_outlier & ~d.ship & ~d.seam
    normal = ~d.physics_outlier & ~d.ship & ~d.seam
    groups = [(normal, "#b8bdc2", 2, 0.25, f"normal ({normal.sum():,})"),
              (natural, "#1e78c8", 5, 0.6, f"unusual but natural, kept ({natural.sum():,})"),
              (d.seam, "#e8a33d", 9, 0.9, f"sub-swath seam, removed ({d.seam.sum():,})"),
              (d.ship, "#c0392b", 9, 0.9, f"ship or platform, removed ({d.ship.sum():,})")]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.8), sharex=True)
    for ax, col, lab in zip(axs, ["vv_db_linmean", "vh_db_linmean"], ["VV", "VH"]):
        for m, c, s, a, label in groups:
            ax.scatter(d.loc[m, "nora3_ff"], d.loc[m, col], s=s, c=c, alpha=a, linewidths=0, label=label)
        med = d[normal].groupby(pd.cut(d.loc[normal, "nora3_ff"], np.arange(2, 26, 1)), observed=True)[col].median()
        ax.plot([b.mid for b in med.index], med.values, "k-", lw=1.5, label="median of normal patches")
        ax.set(xlabel="NORA3 wind speed [m/s]", ylabel=f"mean {lab} brightness [dB]",
               title=f"{lab} brightness against wind ({len(d):,} patches)")
        ax.grid(alpha=0.3)
    leg = axs[0].legend(fontsize=8, markerscale=2.5, loc="lower right")
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.suptitle("Outliers in the dataset: brightness should rise with wind; points far from the trend are outliers",
                 fontsize=11)
    fig.tight_layout()
    out = FIGURES / f"eda_outlier_scatter_{name}.png"
    fig.savefig(out, dpi=140)
    print("saved", out)


if __name__ == "__main__":
    main()
