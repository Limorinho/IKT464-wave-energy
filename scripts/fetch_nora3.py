"""Extract a NORA3 hourly wave time series at a configured site and compute wave power.

Usage:  uv run python scripts/fetch_nora3.py [--site breisundet]

Outputs
  data/raw/nora3_<site>_<start>_<end>.nc         point time series as retrieved
  data/processed/nora3_<site>_<start>_<end>.parquet  QC'd series + wave power
  figures/nora3_<site>_<start>_<end>.png         overview plot
"""

import argparse
import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy import nora3
from wave_energy.config import DATA_PROCESSED, DATA_RAW, FIGURES, load_config, period_days
from wave_energy.wave_power import deep_water_power, finite_depth_power, is_deep_water

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("fetch_nora3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="breisundet")
    args = ap.parse_args()

    cfg = load_config()
    site = cfg["sites"][args.site]
    template = cfg["nora3"]["url_template"]
    dates = period_days(cfg)
    tag = f"{args.site}_{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}"

    grid = nora3.load_grid(template, dates[0])
    point = nora3.nearest_sea_point(grid, site["lat"], site["lon"])
    log.info("Nearest NORA3 sea point: %s", json.dumps(point))

    raw_path = DATA_RAW / f"nora3_{tag}.nc"
    ds = nora3.fetch_point(template, dates, point, cfg["nora3"]["variables"])
    ds.attrs["site"] = args.site
    ds.to_netcdf(raw_path)
    log.info("Saved %s (%d of %d days)", raw_path, ds.attrs["n_days_retrieved"], len(dates))

    # --- QC: to a regular hourly index so gaps are explicit ---
    df = ds.drop_vars([c for c in ds.coords if c != "time"]).to_dataframe()
    full_index = pd.date_range(dates[0], dates[-1] + pd.Timedelta(hours=23), freq="h", name="time")
    df = df.reindex(full_index)
    qc = {
        "expected_hours": len(full_index),
        "missing_hours": int(df["hs"].isna().sum()),
        "nonpositive_hs_or_te": int(((df["hs"] <= 0) | (df["tmp"] <= 0)).sum()),
    }
    df.loc[(df["hs"] <= 0) | (df["tmp"] <= 0), ["hs", "tmp"]] = np.nan

    # --- Wave power (theoretical resource, W/m -> kW/m) ---
    depth = point["model_depth_m"]
    df["P_deep_kWm"] = deep_water_power(df["hs"], df["tmp"]) / 1e3
    df["P_finite_kWm"] = finite_depth_power(df["hs"], df["tmp"], depth) / 1e3
    df["deep_water"] = is_deep_water(df["tmp"], depth)
    qc["deep_water_fraction"] = float(df["deep_water"][df["tmp"].notna()].mean())
    log.info("QC: %s", qc)

    out = DATA_PROCESSED / f"nora3_{tag}.parquet"
    df.to_parquet(out)
    (DATA_PROCESSED / f"nora3_{tag}.meta.json").write_text(
        json.dumps({"site": site, "point": point, "qc": qc, "te_variable": "tmp (Tm-1,0)"}, indent=2)
    )
    log.info("Saved %s", out)

    summary = df[["hs", "tmp", "tp", "P_deep_kWm", "P_finite_kWm"]].describe(percentiles=[0.1, 0.5, 0.9]).T
    print(summary.round(2).to_string())

    # --- Overview figure ---
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    axes[0].plot(df.index, df["hs"], label="Hs total")
    axes[0].plot(df.index, df["hs_swell"], label="Hs swell", alpha=0.7)
    axes[0].plot(df.index, df["hs_sea"], label="Hs wind sea", alpha=0.7)
    axes[0].set_ylabel("Hs [m]")
    axes[0].legend(loc="upper right")
    axes[1].plot(df.index, df["tmp"], label="Te = Tm-1,0")
    axes[1].plot(df.index, df["tp"], label="Tp", alpha=0.6)
    axes[1].set_ylabel("Period [s]")
    axes[1].legend(loc="upper right")
    axes[2].plot(df.index, df["P_deep_kWm"], label="deep-water formula")
    axes[2].plot(df.index, df["P_finite_kWm"], label=f"finite depth (h = {depth:.0f} m)", alpha=0.8)
    axes[2].set_ylabel("P [kW/m]")
    axes[2].legend(loc="upper right")
    fig.suptitle(
        f"NORA3 at {site['description']}\n"
        f"grid point {point['grid_lat']:.4f}N {point['grid_lon']:.4f}E, "
        f"{point['distance_km']:.2f} km from site, model depth {depth:.0f} m"
    )
    fig.tight_layout()
    fig_path = FIGURES / f"nora3_{tag}.png"
    fig.savefig(fig_path, dpi=130)
    log.info("Saved %s", fig_path)


if __name__ == "__main__":
    main()
