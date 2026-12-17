"""Compare NORA3 with in-situ buoy observations at a site.

Needs the NORA3 point series from scripts/fetch_nora3.py.
Usage:  uv run python scripts/compare_buoy.py [--site breisundet]

Pairing: NORA3 `hs`/`tm1`/`tm2`/`tp`/`thq` vs buoy `Hm0`/`Tm01`/`Tm02`/`Tp`/`Mdir`.
NORA3 direction is "going to", the buoy's is "coming from"; NORA3 is flipped by 180 deg.
The buoy has no Tm-1,0, so wave power is not compared directly; Hs and Tm01 are
the closest proxies (P ~ Hs^2 Te).

Outputs
  data/raw/buoy_<site>_<start>_<end>.parquet          10-min records as retrieved
  data/processed/buoy_vs_nora3_<site>_<start>_<end>.parquet  hourly paired series
  data/processed/buoy_vs_nora3_<site>_<start>_<end>.json     agreement statistics
  figures/buoy_vs_nora3_<site>_<start>_<end>.png
"""

import argparse
import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy import buoy
from wave_energy.config import DATA_PROCESSED, DATA_RAW, FIGURES, load_config, period_days
from wave_energy.stats import agreement, angle_diff_deg, circular_agreement

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("compare_buoy")

PAIRS = [("hs", "Hm0", "Hs [m]"), ("tm1", "Tm01", "Tm01 [s]"), ("tm2", "Tm02", "Tm02 [s]"), ("tp", "Tp", "Tp [s]")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="breisundet")
    args = ap.parse_args()

    cfg = load_config()
    site = cfg["sites"][args.site]
    dates = period_days(cfg)
    tag = f"{args.site}_{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}"

    nora = pd.read_parquet(DATA_PROCESSED / f"nora3_{tag}.parquet")
    raw = buoy.fetch_months(site["buoy"]["url_template"], dates)
    raw.to_parquet(DATA_RAW / f"buoy_{tag}.parquet")
    obs = buoy.to_hourly(raw)
    log.info("Buoy: %d raw records -> %d valid hours (of %d)", len(raw), len(obs), len(nora))

    df = nora.join(obs, how="left")
    df["nora_dir_from"] = (df["thq"] + 180) % 360
    df.to_parquet(DATA_PROCESSED / f"buoy_vs_nora3_{tag}.parquet")

    stats = {n: agreement(df[n], df[b]) for n, b, _ in PAIRS}
    # Hs split by sea state, since errors often scale with Hs
    for lo, hi in [(0, 1), (1, 3), (3, 99)]:
        sel = (df["Hm0"] >= lo) & (df["Hm0"] < hi)
        stats[f"hs_obs_{lo}-{hi}m"] = agreement(df.loc[sel, "hs"], df.loc[sel, "Hm0"])
    stats["direction_from"] = circular_agreement(df["nora_dir_from"], df["Mdir"])
    # Time-integrated Hs^2 is proportional to energy for a fixed period
    both = df[["hs", "Hm0"]].dropna()
    stats["hs2_ratio_nora_over_buoy"] = float((both["hs"] ** 2).sum() / (both["Hm0"] ** 2).sum())
    meta = {"site": site["description"], "buoy_history": raw.attrs.get("history", ""),
            "hourly_pairing": "10-min records centred within +-30 min of the NORA3 hour, >=4 records",
            "stats": stats}
    (DATA_PROCESSED / f"buoy_vs_nora3_{tag}.json").write_text(json.dumps(meta, indent=2))

    table = pd.DataFrame(stats).T[["n", "obs_mean", "model_mean", "bias", "rmse", "r", "scatter_index"]]
    print(table.drop(index=["direction_from", "hs2_ratio_nora_over_buoy"], errors="ignore").round(3).to_string())
    print("direction (from):", {k: round(v, 1) for k, v in stats["direction_from"].items()})
    print("sum(Hs^2) NORA3 / buoy:", round(stats["hs2_ratio_nora_over_buoy"], 3))

    # --- Figure ---
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(3, 1, 1)
    ax.plot(df.index, df["Hm0"], "k.", ms=2, label="buoy Hm0 (hourly)")
    ax.plot(df.index, df["hs"], "C0-", lw=1, label="NORA3 hs")
    ax.set_ylabel("Hs [m]")
    ax.legend(loc="upper left")
    ax.set_title(f"NORA3 vs buoy, {site['description']}")
    ax = fig.add_subplot(3, 1, 2, sharex=ax)
    ax.plot(df.index, df["Mdir"], "k.", ms=2, label="buoy Mdir (from)")
    ax.plot(df.index, df["nora_dir_from"], "C1.", ms=2, label="NORA3 thq + 180 (from)")
    ax.set_ylabel("Direction [deg]")
    ax.set_ylim(0, 360)
    ax.legend(loc="upper left")
    for k, (n, b, label) in enumerate(PAIRS):
        ax = fig.add_subplot(3, 4, 9 + k)
        s = stats[n]
        ax.plot(df[b], df[n], ".", ms=3, alpha=0.5)
        lim = [0, np.nanmax(df[[n, b]].values) * 1.05]
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal")
        ax.set_xlabel(f"buoy {label}")
        ax.set_ylabel(f"NORA3 {label}")
        ax.set_title(f"n={s['n']} bias={s['bias']:.2f} RMSE={s['rmse']:.2f}\nr={s['r']:.2f} SI={s['scatter_index']:.2f}", fontsize=8)
    fig.tight_layout()
    out = FIGURES / f"buoy_vs_nora3_{tag}.png"
    fig.savefig(out, dpi=130)
    log.info("Saved %s", out)


if __name__ == "__main__":
    main()
