"""Figure: brightness seams at the joins between Sentinel-1 IW sub-swaths.

Top row: patches flagged as seams (straight step along a line of constant incidence angle).
Bottom row, left: patches with natural edges (slicks, fronts) that are NOT flagged.
Bottom row, right: size of the step at the join against NORA3 wind speed, for every patch
that crosses a join: large steps occur almost only at low wind, where the signal is close
to the instrument noise.

Usage:  uv run python scripts/seam_examples.py   (after scripts/make_features.py)
Output: figures/subswath_seams_<name>.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy.config import DATA_PROCESSED, FIGURES, load_config


def show(ax, row, title):
    x = np.load(row.npz_path)["patches"][int(row.npz_index)].astype(np.float32)
    vv = x[0]
    ax.imshow(vv, cmap="gray", vmin=np.percentile(vv, 2), vmax=np.percentile(vv, 98))
    if np.isfinite(row.seam_join_deg):
        cs = ax.contour(x[2], levels=[row.seam_join_deg], colors="#e8a33d", linewidths=1.0, linestyles="--")
        cs.set_alpha(0.9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=8.5)


def main():
    cfg = load_config()
    name = cfg["dataset"]["name"]
    d = pd.read_parquet(DATA_PROCESSED / f"dataset_{name}" / "features.parquet")
    seams = d[d.flag_subswath_seam].sort_values("seam_min_quarter_db", ascending=False)
    # strong, medium and weak examples (by the weakest-quarter step)
    picks = [seams.iloc[int(q * (len(seams) - 1))] for q in (0.05, 0.3, 0.6, 0.95)]
    # Natural edges: strongly structured patches that cross a join but are not flagged
    natural = d[d.seam_join_deg.notna() & ~d.flag_subswath_seam & ~d.flag_bright_target].nlargest(200, "vv_db_std")
    nat = [natural.iloc[0], natural.iloc[100]]

    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 4, hspace=0.32, wspace=0.08)
    for i, r in enumerate(picks):
        show(fig.add_subplot(gs[0, i]), r, f"seam: step {r.seam_step_db:+.1f} dB at {r.seam_join_deg:.2f}°\n"
                                           f"{r.region}, {pd.Timestamp(r.sar_time):%Y-%m-%d}, wind {r.nora3_ff:.1f} m/s")
    for i, r in enumerate(nat):
        show(fig.add_subplot(gs[1, i]), r, f"natural edge, not flagged\n"
                                           f"{r.region}, {pd.Timestamp(r.sar_time):%Y-%m-%d}, wind {r.nora3_ff:.1f} m/s")
    ax = fig.add_subplot(gs[1, 2:])
    cross = d[d.seam_join_deg.notna()]
    y = cross.seam_min_quarter_db.clip(lower=0.01)
    ax.scatter(cross.nora3_ff, y, s=3, alpha=0.25, c="#8c9399", label="crosses a join")
    f = cross[cross.flag_subswath_seam]
    ax.scatter(f.nora3_ff, f.seam_min_quarter_db, s=5, alpha=0.6, c="#c0392b", label="flagged seam")
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set(yscale="log", ylim=(0.01, 30), xlabel="NORA3 wind speed [m/s]",
           ylabel="step along the whole join (weakest quarter) [dB]",
           title=f"{len(cross):,} patches cross a sub-swath join; {len(f):,} flagged ({100 * len(f) / len(d):.1f}% of all)")
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3, which="both")
    fig.suptitle("Sentinel-1 VV patches (5.12 km): brightness seams where IW sub-swaths are joined "
                 "(dashed line = join, constant incidence angle)", fontsize=11)
    out = FIGURES / f"subswath_seams_{name}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print("saved", out)


if __name__ == "__main__":
    main()
