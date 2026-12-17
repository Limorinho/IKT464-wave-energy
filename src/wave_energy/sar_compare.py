"""Compare one Sentinel-1 scene with NORA3 at the same hour.

For each configured sea patch: SAR image-spectrum peak (wavelength, axis),
patch-mean sigma0, incidence angle and satellite heading, next to NORA3 wave
and wind parameters at the nearest grid cell. Optionally draws a quicklook.
"""

import json
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from rasterio.transform import rowcol
from rasterio.warp import transform as warp_transform

from . import nora3
from . import sentinel1 as s1
from .config import DATA_PROCESSED, DATA_RAW, FIGURES
from .wave_power import wavenumber

log = logging.getLogger(__name__)

RES = 10.0
NORA3_MAP_VARS = ["hs", "tp", "tmp", "thq", "Pdir", "ff", "dd"]


def scene_time(scene: str) -> pd.Timestamp:
    return pd.Timestamp(re.search(r"_(\d{8}T\d{6})_", scene).group(1))


def _find(folder: Path, pattern: str) -> Path:
    hits = sorted(folder.rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"No {pattern} under {folder}; run scripts/fetch_sentinel1.py first")
    return hits[0]


def platform_heading(annotation_xml: Path) -> float:
    """Satellite heading [deg true] from the product annotation."""
    return float(ET.parse(annotation_xml).getroot().find(".//platformHeading").text)


def analyze_scene(cfg: dict, site_name: str, scene: str, make_figure: bool = True) -> dict:
    c1, site = cfg["sentinel1"], cfg["sites"][site_name]
    sar = site["sar"]
    scene_dir = DATA_RAW / "sentinel1" / scene
    t_sar = scene_time(scene)
    tag = f"{site_name}_{t_sar:%Y%m%dT%H%M}"

    # --- SAR: calibrated sigma0 crop on a UTM grid ---
    ann = _find(scene_dir / "annotation", "s1*-vv-*.xml")
    sigma0, tr, crs, inc = s1.calibrated_crop(
        _find(scene_dir / "measurement", "*-vv-*.tiff"), ann,
        _find(scene_dir / "annotation" / "calibration", "calibration-*-vv-*.xml"),
        sar["aoi"], dst_epsg=c1["utm_epsg"], res=RES,
    )
    heading = platform_heading(ann)
    s1.save_geotiff(DATA_PROCESSED / f"s1_{tag}_sigma0_vv.tif", sigma0, tr, crs, scene=scene,
                    quantity="sigma0_vv_linear", noise_removed="no")
    log.info("%s: crop %s, %.0f%% valid, heading %.1f", tag, sigma0.shape, 100 * np.isfinite(sigma0).mean(), heading)

    # --- NORA3 map for the nearest hour ---
    template = cfg["nora3"]["url_template"]
    grid = nora3.load_grid(template, t_sar.normalize())
    nmap = nora3.fetch_map(template, grid, t_sar, sar["aoi"], NORA3_MAP_VARS)
    t_nora = pd.Timestamp(nmap.time.values)
    nmap.encoding.pop("unlimited_dims", None)
    nmap.to_netcdf(DATA_RAW / f"nora3_map_{tag}.nc")

    # --- Spectra of sea patches, compared with NORA3 at the patch ---
    half = int(sar["patch_size_m"] / RES / 2)
    results, spectra, patches = {}, {}, {}
    for name, pt in sar["patches"].items():
        (x,), (y,) = warp_transform("EPSG:4326", crs, [pt["lon"]], [pt["lat"]])
        r, c = rowcol(tr, x, y)
        patch = sigma0[max(r - half, 0):r + half, max(c - half, 0):c + half]
        conv = s1.grid_convergence_deg(pt["lon"], pt["lat"], crs)
        d = nora3.haversine_km(pt["lat"], pt["lon"], nmap.latitude.values, nmap.longitude.values)
        k = np.unravel_index(np.nanargmin(d), d.shape)
        n = {v: float(nmap[v].values[k]) for v in NORA3_MAP_VARS + ["model_depth"]}
        res = {
            "nora3": n,
            "nora3_wavelength_at_tp_m": float(2 * np.pi / wavenumber(n["tp"], n["model_depth"])),
            "nora3_peak_axis_true_deg": n["Pdir"] % 180,
            "patch_centre_utm": [x, y],
            "nora3_distance_km": float(d[k]),
            "heading_deg": heading,
        }
        try:
            if patch.shape != (2 * half, 2 * half):
                raise ValueError("patch extends outside the crop")
            sp = s1.image_spectrum(patch, dx=RES)
            spectra[name], patches[name] = sp, patch
            axis_true = (sp["peak_bearing_deg"] - conv) % 180
            res.update({
                "sar_peak_wavelength_m": sp["peak_wavelength_m"],
                "sar_peak_axis_true_deg": axis_true,
                "sar_peak_to_band_mean": sp["peak_to_band_mean"],
                "mean_sigma0_db": float(10 * np.log10(np.nanmean(patch))),
                "incidence_deg": float(np.nanmean(inc[max(r - half, 0):r + half, max(c - half, 0):c + half])),
            })
        except ValueError as exc:
            res["error"] = str(exc)
        # Angle between NORA3 peak direction and the satellite track (0 = azimuth-travelling,
        # 90 = range-travelling). SAR images range-travelling waves best.
        res["wave_to_track_deg"] = float(abs((n["Pdir"] - heading + 90) % 180 - 90))
        results[name] = res
    summary = {"scene": scene, "sar_time": str(t_sar), "nora3_time": str(t_nora), "patches": results}
    (DATA_PROCESSED / f"s1_{tag}_spectra.json").write_text(json.dumps(summary, indent=2))

    if make_figure:
        _plot(site, sar, scene, t_sar, t_nora, sigma0, tr, crs, nmap, results, spectra, patches,
              FIGURES / f"s1_vs_nora3_{tag}.png")
    return summary


def _plot(site, sar, scene, t_sar, t_nora, sigma0, tr, crs, nmap, results, spectra, patches, out):
    ext_km = [tr.c / 1e3, (tr.c + tr.a * sigma0.shape[1]) / 1e3, (tr.f + tr.e * sigma0.shape[0]) / 1e3, tr.f / 1e3]
    fig = plt.figure(figsize=(15, 11))
    ax1 = fig.add_subplot(2, 2, 1)
    db = 10 * np.log10(sigma0)
    lo, hi = np.nanpercentile(db, [2, 98]) if np.isfinite(db).any() else (-25, 0)
    ax1.imshow(db, extent=ext_km, cmap="gray", vmin=lo, vmax=hi)
    ax1.set_title(f"Sentinel-1 VV sigma0 [dB], {t_sar:%Y-%m-%d %H:%M} UTC")

    ax2 = fig.add_subplot(2, 2, 2, sharex=ax1, sharey=ax1)
    X, Y = warp_transform("EPSG:4326", crs, nmap.longitude.values.ravel(), nmap.latitude.values.ravel())
    X = np.reshape(X, nmap.longitude.shape) / 1e3
    Y = np.reshape(Y, nmap.longitude.shape) / 1e3
    pm = ax2.pcolormesh(X, Y, nmap.hs.values, shading="nearest", cmap="viridis")
    fig.colorbar(pm, ax=ax2, label="Hs [m]")
    th = np.radians(nmap.thq.values)
    ax2.quiver(X, Y, np.sin(th), np.cos(th), scale=40, width=0.002, color="w")
    ax2.set_title(f"NORA3 Hs and mean direction (to), {t_nora:%Y-%m-%d %H:%M} UTC")

    # NORA3 land/sea boundary on the SAR image, as a visual georeferencing check
    sea = np.isfinite(nmap.model_depth.values).astype(float)
    ax1.contour(X, Y, sea, levels=[0.5], colors="deepskyblue", linewidths=0.8)
    ax1.plot([], [], color="deepskyblue", lw=0.8, label="NORA3 coastline (3 km)")

    (bx,), (by,) = warp_transform("EPSG:4326", crs, [site["lon"]], [site["lat"]])
    for ax in (ax1, ax2):
        ax.set_xlim(ext_km[0], ext_km[1])
        ax.set_ylim(ext_km[2], ext_km[3])
        ax.plot(bx / 1e3, by / 1e3, "r^", ms=9, label="buoy")
        for name, res in results.items():
            cx, cy = np.array(res["patch_centre_utm"]) / 1e3
            s = sar["patch_size_m"] / 1e3
            ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fill=False, ec="orange", lw=1.5))
            ax.annotate(name, (cx, cy + s / 2), color="orange", ha="center", va="bottom")
        ax.set_xlabel("UTM 32N easting [km]")
        ax.set_ylabel("northing [km]")
    ax1.legend(loc="lower right")

    kmax = 2 * np.pi / 80
    for idx, (name, sp) in enumerate(spectra.items()):
        res = results[name]
        ax = fig.add_subplot(2, 4, 5 + idx * 2)
        ax.pcolormesh(sp["kx"], sp["ky"], np.where(sp["band"], sp["power"], np.nan), shading="nearest", cmap="magma")
        ax.set_xlim(-kmax, kmax)
        ax.set_ylim(-kmax, kmax)
        ax.set_aspect("equal")
        k_n = 2 * np.pi / res["nora3_wavelength_at_tp_m"]
        ax.add_patch(plt.Circle((0, 0), k_n, fill=False, ls="--", color="c",
                                label=f"NORA3 Tp: {res['nora3_wavelength_at_tp_m']:.0f} m"))
        a = np.radians(res["nora3"]["Pdir"])
        ax.plot([-k_n * np.sin(a), k_n * np.sin(a)], [-k_n * np.cos(a), k_n * np.cos(a)], "c-", lw=1, label="NORA3 peak dir")
        ax.set_title(f"{name}: SAR peak {res['sar_peak_wavelength_m']:.0f} m, axis {res['sar_peak_axis_true_deg']:.0f}°\n"
                     f"NORA3 Hs {res['nora3']['hs']:.1f} m, Tp {res['nora3']['tp']:.1f} s, "
                     f"Pdir {res['nora3']['Pdir']:.0f}° (to)", fontsize=9)
        ax.set_xlabel("k east [rad/m]")
        ax.set_ylabel("k north [rad/m]")
        ax.legend(fontsize=7, loc="lower left")
        ax_p = fig.add_subplot(2, 4, 6 + idx * 2)
        p_db = 10 * np.log10(patches[name])
        ax_p.imshow(p_db, cmap="gray", vmin=np.nanpercentile(p_db, 2), vmax=np.nanpercentile(p_db, 98))
        ax_p.set_title(f"{name} patch ({sar['patch_size_m'] / 1e3:.0f} km, north up)", fontsize=9)
        ax_p.axis("off")

    fig.suptitle(f"{scene}\nSAR spectra: 180° ambiguous, no noise removal. Theoretical resource only.", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    log.info("Saved %s", out)
