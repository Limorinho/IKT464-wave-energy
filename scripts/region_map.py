"""Map of the study regions on the NORA3 domain (water depth, land in grey).

The coastline comes from the NORA3 grid itself (cells without a model depth are
land), so no external map data is needed. Each region is marked with its
analysis area and labelled with the mean NORA3 wave power for the dataset period.

Usage:  uv run python scripts/region_map.py
Output: figures/region_map.png
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LogNorm
from matplotlib.patches import Polygon

from wave_energy.config import DATA_PROCESSED, DATA_RAW, FIGURES, load_config
from wave_energy.regions import region_geometry

LON0, LON1, LAT0, LAT1 = -2.0, 22.0, 54.5, 71.8


def main():
    cfg = load_config()
    g = xr.open_dataset(DATA_RAW / "nora3_grid.nc")
    lat, lon, depth = g.latitude.values.ravel(), g.longitude.values.ravel(), g.model_depth.values.ravel()
    # Keep only grid points inside the map (the rotated grid's longitudes jump elsewhere in the domain)
    inside = (lon > LON0 - 1) & (lon < LON1 + 1) & (lat > LAT0 - 1) & (lat < LAT1 + 1)
    lat, lon, depth = lat[inside], lon[inside], depth[inside]
    is_sea = np.isfinite(depth) & (depth > 0)
    start, end = pd.Timestamp(cfg["dataset"]["start"]), pd.Timestamp(cfg["dataset"]["end"])
    hourly = pd.read_parquet(DATA_PROCESSED / f"nora3_regions_hourly_{start:%Y}_{end:%Y}.parquet")
    mean_p = hourly.groupby("region").P_finite_kWm.mean()
    n_patches = pd.read_parquet(DATA_PROCESSED / f"dataset_{cfg['dataset']['name']}" / "index.parquet") \
        .query("status == 'ok'").groupby("region").size()

    fig, ax = plt.subplots(figsize=(9, 11))
    ax.set_facecolor("#f4f6f8")
    # Each NORA3 grid point (3 km) drawn as a small square: land grey, sea coloured by depth
    ax.scatter(lon[~is_sea], lat[~is_sea], s=3.2, marker="s", c="#c9c4b8", linewidths=0, rasterized=True)
    pm = ax.scatter(lon[is_sea], lat[is_sea], s=3.2, marker="s", c=depth[is_sea], cmap="Blues",
                    norm=LogNorm(vmin=20, vmax=3500), linewidths=0, rasterized=True)
    cb = fig.colorbar(pm, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("water depth [m] (NORA3 model)")

    offsets = {"south_sn2": (3.2, -0.9), "west_stad": (-5.0, 1.0), "north_lofoten": (-9.0, 1.2)}
    for name, r in cfg["regions"].items():
        _, aoi, _, latlons = region_geometry(r, cfg["dataset"])
        lo0, la0, lo1, la1 = aoi
        ax.add_patch(Polygon([(lo0, la0), (lo1, la0), (lo1, la1), (lo0, la1)], closed=True, fill=False,
                             ec="#d1361b", lw=2, zorder=5))
        ax.plot(r["lon"], r["lat"], "o", color="#d1361b", ms=5, zorder=6)
        label = (f"{r['description'].split(',')[0]}\n{r['lat']:.2f}° N, {r['lon']:.2f}° E, ~{r['nora3_depth_m']} m deep\n"
                 f"mean wave power {mean_p[name]:.0f} kW/m\n{n_patches.get(name, 0):,} radar patches")
        dx, dy = offsets.get(name, (2, 1))
        ax.annotate(label, (r["lon"], r["lat"]), (r["lon"] + dx, r["lat"] + dy), fontsize=9, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#d1361b", alpha=0.95),
                    arrowprops=dict(arrowstyle="-", color="#d1361b", lw=1.2))
    b = cfg["sites"]["breisundet"]
    ax.plot(b["lon"], b["lat"], "^", color="#1b6e3a", ms=9, zorder=6)
    ax.annotate("Breisundet wave buoy\n(validation of NORA3)", (b["lon"], b["lat"]), (b["lon"] + 2.2, b["lat"] - 1.6),
                fontsize=8.5, zorder=7, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1b6e3a", alpha=0.95),
                arrowprops=dict(arrowstyle="-", color="#1b6e3a", lw=1.2))
    for txt, x, y, col in [("North Sea", 2.5, 57.8, "#37474f"), ("Norwegian Sea", 3.0, 66.5, "white"),
                           ("NORWAY", 11.5, 63.2, "#37474f"), ("SWEDEN", 16.0, 62.0, "#37474f")]:
        ax.text(x, y, txt, fontsize=10, style="italic", color=col, ha="center")
    ax.set_xlim(LON0, LON1)
    ax.set_ylim(LAT0, LAT1)
    ax.set_aspect(1 / np.cos(np.radians((LAT0 + LAT1) / 2)))
    ax.set_xlabel("longitude [°E]")
    ax.set_ylabel("latitude [°N]")
    ax.grid(alpha=0.25)
    ax.set_title(f"Study regions: Sentinel-1 + NORA3 wave power, {start:%Y}–{end:%Y}\n"
                 "red boxes = analysis areas (3 × 3 radar patches of 5.12 km each)", fontsize=11)
    fig.tight_layout()
    out = FIGURES / "region_map.png"
    fig.savefig(out, dpi=150)
    print("saved", out, "| mean P_finite:", mean_p.round(1).to_dict())


if __name__ == "__main__":
    main()
