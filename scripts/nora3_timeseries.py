"""NORA3 hourly wave time series at the region centres, 3-day resampling and seasons by year.

Sentinel-1 sees each region about every 3 days, so the comparison time scale
between satellite estimates and NORA3 is a 3-day mean. This script builds the
NORA3 side of that comparison for the dataset period (config `dataset:`).

It also fills the label cache used by scripts/build_dataset.py
(src/wave_energy/nora3_cache.py): hourly values at all 9 patch cells of every
region, one OPeNDAP request per region and day, so the dataset build needs no
further NORA3 requests. The region series uses the centre patch (patch_id 4).

Usage:  uv run python scripts/nora3_timeseries.py [--workers 3]

Outputs
  data/raw/nora3_cells/<YYYY-MM>.parquet                 monthly cache (resumable)
  data/processed/nora3_regions_hourly_<start>_<end>.parquet
  data/processed/nora3_regions_3day_<start>_<end>.parquet
  data/processed/nora3_regions_seasons_<start>_<end>.csv  seasonal mean/median power per region and year
  figures/nora3_regions_3day_<start>_<end>.png
  figures/nora3_regions_seasons_<start>_<end>.png
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy import nora3_cache
from wave_energy.config import DATA_PROCESSED, FIGURES, load_config
from wave_energy.wave_power import finite_depth_power

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("nora3_timeseries")

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def season_year(t: pd.Series) -> pd.Series:
    """Winter (DJF) is labelled with the year of its January."""
    return t.dt.year + (t.dt.month == 12).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config()
    ds_cfg, template = cfg["dataset"], cfg["nora3"]["url_template"]
    start, end = pd.Timestamp(ds_cfg["start"]), pd.Timestamp(ds_cfg["end"])
    tag = f"{start:%Y}_{end:%Y}"

    cells = nora3_cache.label_cells(cfg)
    centre = cells[cells.patch_id == (len(cells[cells.region == cells.region.iloc[0]]) // 2)]
    depth = dict(zip(centre.region, centre.model_depth))
    log.info("Label cells: %d (centre depths %s)", len(cells), {k: round(v) for k, v in depth.items()})

    months = pd.date_range(start, end, freq="MS")
    todo = [m for m in months if not nora3_cache.month_path(m).exists()]
    log.info("%d of %d months to fetch", len(todo), len(months))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(nora3_cache.fetch_month, cfg, m): m for m in todo}
        for f in as_completed(futs):
            m = futs[f]
            try:
                f.result().to_parquet(nora3_cache.month_path(m))
                log.info("month %s done", f"{m:%Y-%m}")
            except Exception:
                log.exception("month %s failed (re-run to retry)", f"{m:%Y-%m}")

    have = [nora3_cache.month_path(m) for m in months if nora3_cache.month_path(m).exists()]
    if len(have) < len(months):
        log.warning("%d months missing; outputs cover the fetched months only", len(months) - len(have))
    allc = pd.concat([pd.read_parquet(p) for p in have], ignore_index=True)
    hourly = allc.merge(centre[["region", "patch_id"]], on=["region", "patch_id"]).drop(columns="patch_id")
    hourly["depth_m"] = hourly["region"].map(depth)
    ok = (hourly.hs > 0) & (hourly.tmp > 0)
    hourly["P_finite_kWm"] = np.where(ok, finite_depth_power(hourly.hs.where(ok, 1), hourly.tmp.where(ok, 1),
                                                             hourly.depth_m) / 1e3, np.nan)
    hourly.to_parquet(DATA_PROCESSED / f"nora3_regions_hourly_{tag}.parquet")

    # 3-day means: the time scale of the Sentinel-1 revisit
    three = (hourly.set_index("time").groupby("region")[["hs", "tmp", "ff", "P_finite_kWm"]]
             .resample("3D").mean().reset_index())
    three.to_parquet(DATA_PROCESSED / f"nora3_regions_3day_{tag}.parquet")

    # Seasons by year
    hourly["season"] = hourly.time.dt.month.map(SEASONS)
    hourly["season_year"] = season_year(hourly.time)
    seas = (hourly.groupby(["region", "season_year", "season"]).P_finite_kWm
            .agg(mean="mean", median="median", p90=lambda x: x.quantile(0.9), hours="count").reset_index())
    # Drop incomplete winters at the edges (Dec of the last year, Jan-Feb of the first)
    seas = seas[seas.hours > 0.8 * seas.groupby("season").hours.transform("max")]
    seas.round(2).to_csv(DATA_PROCESSED / f"nora3_regions_seasons_{tag}.csv", index=False)
    print(seas.pivot_table(index=["region", "season"], columns="season_year", values="mean").round(1).to_string())

    regions = list(cfg["regions"])
    labels = {r: cfg["regions"][r]["description"].split(",")[0] for r in regions}

    fig, axs = plt.subplots(len(regions), 1, figsize=(14, 3.2 * len(regions)), sharex=True)
    for ax, r in zip(np.atleast_1d(axs), regions):
        s = three[three.region == r]
        ax.fill_between(s.time, s.P_finite_kWm, color="C0", alpha=0.35, lw=0)
        ax.plot(s.time, s.P_finite_kWm, color="C0", lw=0.8)
        ax.set_ylabel("P [kW/m]")
        ax.set_title(f"{labels[r]}: NORA3 wave power, 3-day means")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / f"nora3_regions_3day_{tag}.png", dpi=130)
    plt.close(fig)

    order = ["DJF", "MAM", "JJA", "SON"]
    fig, axs = plt.subplots(1, len(regions), figsize=(5 * len(regions), 4), sharey=True)
    for ax, r in zip(np.atleast_1d(axs), regions):
        t = seas[seas.region == r].pivot(index="season", columns="season_year", values="mean").reindex(order)
        years = list(t.columns)
        w = 0.8 / max(len(years), 1)
        for k, y in enumerate(years):
            ax.bar(np.arange(len(order)) + (k - (len(years) - 1) / 2) * w, t[y], width=w, label=str(y))
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(["Winter", "Spring", "Summer", "Autumn"])
        ax.set_title(labels[r])
        ax.grid(axis="y", alpha=0.3)
    np.atleast_1d(axs)[0].set_ylabel("mean wave power [kW/m]")
    np.atleast_1d(axs)[0].legend(title="year", fontsize=8)
    fig.suptitle("Seasonal mean wave power by year (NORA3, finite depth; winter = Dec-Feb, labelled by January's year)")
    fig.tight_layout()
    fig.savefig(FIGURES / f"nora3_regions_seasons_{tag}.png", dpi=130)
    plt.close(fig)
    log.info("Saved figures and tables for %s", tag)


if __name__ == "__main__":
    main()
