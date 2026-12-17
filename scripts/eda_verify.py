"""EDA, data verification and alignment figures for the Sentinel-1 + NORA3 dataset.

Usage:  uv run python scripts/eda_verify.py

Outputs
  figures/eda_<name>.png         labels by region and season, samples per year/satellite, geometry
  figures/verify_gmf_<name>.png  physics check of the radar data against the known C-band wind response
  figures/alignment_<name>.png   how the 3 km NORA3 grid and the 5.12 km radar patches line up
  data/processed/dataset_<name>/verification.json

Verification idea: C-band VV backscatter over the ocean follows a geophysical
model function (CMOD5.N, Hersbach 2010): it rises with wind speed, falls with
incidence angle, and is highest when the radar looks into the wind (upwind),
lowest across the wind. If the radar values, the NORA3 winds, the times and the
locations are all matched correctly, this signature must appear in our data.
A timing or location error would wash out the wind-direction signature.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from rasterio.warp import transform as warp_transform

from wave_energy import nora3_cache
from wave_energy.config import DATA_PROCESSED, DATA_RAW, FIGURES, load_config
from wave_energy.regions import region_geometry

SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}
ORDER = ["Winter", "Spring", "Summer", "Autumn"]


def eda(d, labels, name):
    regions = list(labels)
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    for k, (col, lab, log) in enumerate([("nora3_hs", "Hs [m]", False), ("nora3_tmp", "Te [s]", False),
                                         ("P_finite_kWm", "Wave power [kW/m]", True)]):
        ax = axs[0, k]
        data = [d.loc[d.region == r, col] for r in regions]
        bins = np.logspace(np.log10(0.1), np.log10(1000), 40) if log else 40
        ax.hist(data, bins=bins, histtype="step", lw=1.5, label=[labels[r] for r in regions], density=True)
        if log:
            ax.set_xscale("log")
        ax.set(xlabel=lab, ylabel="density")
    axs[0, 0].legend(fontsize=8)
    ax = axs[1, 0]
    t = d.groupby(["region", "season"]).P_finite_kWm.median().unstack().reindex(columns=ORDER).reindex(regions)
    w = 0.25
    for k, r in enumerate(regions):
        ax.bar(np.arange(4) + (k - 1) * w, t.loc[r], width=w, label=labels[r])
    ax.set(xticks=range(4), xticklabels=ORDER, ylabel="median wave power [kW/m]", title="Median wave power at overpass times")
    ax.legend(fontsize=8)
    ax = axs[1, 1]
    c = d.assign(year=d.sar_time.dt.year, sat=d.scene.str[:3]).groupby(["year", "sat"]).size().unstack(fill_value=0)
    bottom = np.zeros(len(c))
    for s in c.columns:
        ax.bar(c.index, c[s], bottom=bottom, label=f"Sentinel-{s[1:]}")
        bottom += c[s].values
    ax.set(xlabel="year", ylabel="patches", title="Samples per year and satellite")
    ax.legend(fontsize=8)
    ax = axs[1, 2]
    for r in regions:
        ax.hist(d.loc[d.region == r, "incidence_deg"], bins=30, histtype="step", lw=1.5, label=labels[r])
    ax.set(xlabel="incidence angle [deg]", ylabel="patches", title="Viewing geometry")
    fig.suptitle(f"Exploratory data analysis, dataset {name}: {len(d):,} patches, "
                 f"{d.sar_time.min():%Y-%m-%d} to {d.sar_time.max():%Y-%m-%d}")
    fig.tight_layout()
    fig.savefig(FIGURES / f"eda_{name}.png", dpi=130)
    plt.close(fig)


def verify(d, name):
    v = d[~d.flag_wind_floor & ~d.flag_bright_target & ~d.flag_subswath_seam].copy()
    # NORA3 dd is the direction the wind blows TO; Sentinel-1 looks to the right of its track.
    wind_from = (v.nora3_dd + 180) % 360
    look_az = (v.heading_deg + 90) % 360
    v["phi"] = (wind_from - look_az) % 360          # 0 = radar looks into the wind (upwind)
    v["wind_bin"] = pd.cut(v.nora3_ff, np.arange(2, 22, 2))
    v["inc_bin"] = pd.cut(v.incidence_deg, [30, 34, 38, 42, 46])
    base = v.groupby(["wind_bin", "inc_bin"], observed=True).vv_db_linmean.transform("median")
    v["vv_resid"] = v.vv_db_linmean - base
    m = v.nora3_ff.between(6, 16)
    v["phi_bin"] = pd.cut(v.phi, np.arange(0, 361, 30))
    harm = v[m].groupby("phi_bin", observed=True).vv_resid.median()
    centres = np.arange(15, 360, 30)
    up = float(harm.iloc[[0, -1]].mean())
    cross = float(harm.iloc[[2, 3, 8, 9]].mean())
    down = float(harm.iloc[[5, 6]].mean())

    fig, axs = plt.subplots(1, 3, figsize=(17, 5))
    for ib, g in v.groupby("inc_bin", observed=True):
        med = g.groupby("wind_bin", observed=True).vv_db_linmean.median()
        axs[0].plot([b.mid for b in med.index], med.values, "o-", label=f"incidence {ib}")
    axs[0].set(xlabel="NORA3 wind speed [m/s]", ylabel="median VV [dB]",
               title="VV rises with wind and falls with incidence")
    axs[0].legend(fontsize=8)
    axs[0].grid(alpha=0.3)
    for ib, g in v.groupby("inc_bin", observed=True):
        med = g.groupby("wind_bin", observed=True).vh_db_linmean.median()
        axs[1].plot([b.mid for b in med.index], med.values, "o-", label=f"incidence {ib}")
    axs[1].set(xlabel="NORA3 wind speed [m/s]", ylabel="median VH [dB]",
               title="VH rises almost linearly with wind (in dB)")
    axs[1].grid(alpha=0.3)
    axs[2].plot(centres, harm.values, "o-")
    axs[2].axhline(0, color="k", lw=0.6)
    axs[2].set(xlabel="wind direction relative to radar look [deg] (0 = upwind)", ylabel="VV residual [dB]",
               xticks=range(0, 361, 45),
               title=f"Wind-direction signature (6-16 m/s)\nupwind {up:+.1f}, crosswind {cross:+.1f}, downwind {down:+.1f} dB")
    axs[2].grid(alpha=0.3)
    fig.suptitle("Verification against the C-band ocean wind response (CMOD5.N; Hersbach 2010): "
                 "expected shape = rising with wind, falling with incidence, upwind > downwind > crosswind", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGURES / f"verify_gmf_{name}.png", dpi=130)
    plt.close(fig)
    return {"vv_residual_db_upwind": round(up, 2), "vv_residual_db_crosswind": round(cross, 2),
            "vv_residual_db_downwind": round(down, 2), "n_used": int(m.sum()),
            "expected": "upwind > downwind > crosswind (CMOD5.N)"}


def alignment(cfg, labels, name):
    cells = nora3_cache.label_cells(cfg)
    grid = xr.open_dataset(DATA_RAW / "nora3_grid.nc")
    regions = list(labels)
    fig, axs = plt.subplots(1, len(regions), figsize=(6 * len(regions), 6))
    half = cfg["dataset"]["patch_px"] * cfg["dataset"]["res_m"] * cfg["dataset"].get("looks", 1) / 2
    for ax, r in zip(axs, regions):
        epsg, aoi, centres, _ = region_geometry(cfg["regions"][r], cfg["dataset"])
        c = cells[cells.region == r]
        i0, i1, j0, j1 = c.rlat_idx.min() - 3, c.rlat_idx.max() + 4, c.rlon_idx.min() - 3, c.rlon_idx.max() + 4
        lat = grid.latitude.values[i0:i1, j0:j1]
        lon = grid.longitude.values[i0:i1, j0:j1]
        gx, gy = warp_transform("EPSG:4326", f"EPSG:{epsg}", lon.ravel(), lat.ravel())
        ax.scatter(np.array(gx) / 1e3, np.array(gy) / 1e3, s=10, c="grey", label="NORA3 grid points (3 km)")
        lx, ly = warp_transform("EPSG:4326", f"EPSG:{epsg}",
                                grid.longitude.values[c.rlat_idx, c.rlon_idx].tolist(),
                                grid.latitude.values[c.rlat_idx, c.rlon_idx].tolist())
        for k, (x, y) in enumerate(centres):
            ax.add_patch(plt.Rectangle(((x - half) / 1e3, (y - half) / 1e3), 2 * half / 1e3, 2 * half / 1e3,
                                       fill=False, ec="C0", lw=1.2))
            ax.plot([x / 1e3, lx[k] / 1e3], [y / 1e3, ly[k] / 1e3], "C3-", lw=1)
        ax.scatter(np.array(lx) / 1e3, np.array(ly) / 1e3, s=40, c="C3", label="NORA3 cell used as label")
        ax.scatter([x / 1e3 for x, _ in centres], [y / 1e3 for _, y in centres], s=15, c="C0", marker="x",
                   label="patch centre (radar)")
        cx, cy = np.mean([x for x, _ in centres]) / 1e3, np.mean([y for _, y in centres]) / 1e3
        ax.set(xlim=(cx - 14, cx + 14), ylim=(cy - 14, cy + 14), aspect="equal",
               xlabel=f"easting [km] (UTM, EPSG:{epsg})", ylabel="northing [km]",
               title=f"{labels[r]}\nlabel cell {c.cell_dist_km.mean():.1f} km from patch centre on average "
                     f"(max {c.cell_dist_km.max():.1f})")
    axs[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Alignment: radar patches (blue, 5.12 km, on a 20 m UTM grid) and the NORA3 cell that labels each "
                 "(red); labels are interpolated in time to the overpass", fontsize=10, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIGURES / f"alignment_{name}.png", dpi=130)
    plt.close(fig)


def main():
    cfg = load_config()
    name = cfg["dataset"]["name"]
    root = DATA_PROCESSED / f"dataset_{name}"
    d = pd.read_parquet(root / "features.parquet")
    d["sar_time"] = pd.to_datetime(d.sar_time)
    d["season"] = d.sar_time.dt.month.map(SEASON)
    labels = {r: cfg["regions"][r]["description"].split(",")[0] for r in ["south_sn2", "west_stad", "north_lofoten"]}
    eda(d, labels, name)
    ver = verify(d, name)
    alignment(cfg, labels, name)
    (root / "verification.json").write_text(json.dumps(ver, indent=2))
    print(json.dumps(ver, indent=2))


if __name__ == "__main__":
    main()
