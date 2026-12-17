"""Run the SAR vs NORA3 comparison for every Sentinel-1 overpass of a site.

Downloads each scene's VV files (skipping ones already present), analyses it,
and summarises all scenes and patches in one table and figure.

Usage:  uv run python scripts/sar_batch.py [--site breisundet] [--delete-tiff]

Outputs
  data/processed/s1_batch_<site>_<start>_<end>.csv   one row per scene x patch
  data/processed/s1_batch_<site>_<start>_<end>.json  summary statistics
  figures/s1_batch_<site>_<start>_<end>.png
  figures/s1_vs_nora3_<site>_<time>.png            per-scene quicklooks
"""

import argparse
import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from wave_energy import sentinel1 as s1
from wave_energy.config import DATA_PROCESSED, DATA_RAW, FIGURES, load_config, period_days
from wave_energy.sar_compare import analyze_scene
from wave_energy.stats import agreement, angle_diff_deg

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("rasterio").setLevel(logging.WARNING)
log = logging.getLogger("sar_batch")


def flatten(summary: dict) -> list[dict]:
    rows = []
    for name, res in summary["patches"].items():
        row = {"scene": summary["scene"], "sar_time": summary["sar_time"], "nora3_time": summary["nora3_time"], "patch": name}
        row.update({k: v for k, v in res.items() if k not in ("nora3", "patch_centre_utm")})
        row.update({f"nora3_{k}": v for k, v in res["nora3"].items()})
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="breisundet")
    ap.add_argument("--delete-tiff", action="store_true", help="delete each ~0.6 GB VV image after analysis")
    args = ap.parse_args()

    cfg = load_config()
    c1, site = cfg["sentinel1"], cfg["sites"][args.site]
    dates = period_days(cfg)
    tag = f"{args.site}_{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}"

    scenes = s1.search(c1["catalogue_url"], site["lon"], site["lat"], dates[0], dates[-1] + pd.Timedelta(days=1),
                       c1["product_filter"])
    scenes = scenes[scenes.cog].reset_index(drop=True)
    log.info("%d scenes", len(scenes))

    rows = []
    for i, sc in scenes.iterrows():
        log.info("[%d/%d] %s", i + 1, len(scenes), sc["name"])
        try:
            paths = s1.download_scene_files(c1, sc["name"], DATA_RAW / "sentinel1" / sc["name"], pol=c1["polarisation"])
            summary = analyze_scene(cfg, args.site, sc["name"])
            for r in flatten(summary):
                r["orbit_direction"] = sc["orbit_direction"]
                rows.append(r)
            if args.delete_tiff:
                paths["measurement"].unlink()
        except Exception as exc:  # keep going; record the failure
            log.exception("Scene failed: %s", sc["name"])
            rows.append({"scene": sc["name"], "sar_time": str(sc["start"]), "error": f"scene failed: {exc}"})

    df = pd.DataFrame(rows)
    df.to_csv(DATA_PROCESSED / f"s1_batch_{tag}.csv", index=False)
    ok = df[df.get("sar_peak_wavelength_m").notna()] if "sar_peak_wavelength_m" in df else df.iloc[0:0]
    log.info("%d scene-patch pairs, %d with a SAR spectrum", len(df), len(ok))

    # --- Summary statistics ---
    ax_err = angle_diff_deg(ok["sar_peak_axis_true_deg"], ok["nora3_peak_axis_true_deg"], period=180)
    stats = {
        "n_pairs": int(len(ok)),
        "wavelength": agreement(ok["sar_peak_wavelength_m"], ok["nora3_wavelength_at_tp_m"]),
        "axis_abs_diff_deg_median": float(np.median(np.abs(ax_err))) if len(ok) else None,
        "corr_sigma0db_vs_wind": float(np.corrcoef(ok["mean_sigma0_db"], ok["nora3_ff"])[0, 1]) if len(ok) > 2 else None,
        "corr_sigma0db_vs_hs": float(np.corrcoef(ok["mean_sigma0_db"], ok["nora3_hs"])[0, 1]) if len(ok) > 2 else None,
        "corr_peak_contrast_vs_hs": float(np.corrcoef(np.log(ok["sar_peak_to_band_mean"]), ok["nora3_hs"])[0, 1]) if len(ok) > 2 else None,
        "corr_wind_vs_hs": float(np.corrcoef(ok["nora3_ff"], ok["nora3_hs"])[0, 1]) if len(ok) > 2 else None,
    }
    (DATA_PROCESSED / f"s1_batch_{tag}.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    cols = ["sar_time", "patch", "orbit_direction", "nora3_hs", "nora3_tp", "nora3_ff", "wave_to_track_deg",
            "nora3_wavelength_at_tp_m", "sar_peak_wavelength_m", "nora3_peak_axis_true_deg", "sar_peak_axis_true_deg",
            "sar_peak_to_band_mean", "mean_sigma0_db", "incidence_deg", "error"]
    print(df[[c for c in cols if c in df]].round(1).to_string(index=False))

    # --- Summary figure ---
    fig, axs = plt.subplots(2, 3, figsize=(16, 10))
    mk = {"near": "o", "offshore": "s"}
    for name, g in ok.groupby("patch"):
        kw = dict(marker=mk.get(name, "^"), label=name, edgecolor="k", linewidth=0.4)
        sc_ = axs[0, 0].scatter(g["nora3_wavelength_at_tp_m"], g["sar_peak_wavelength_m"], c=g["wave_to_track_deg"],
                                cmap="coolwarm", vmin=0, vmax=90, **kw)
        axs[0, 1].scatter(g["nora3_peak_axis_true_deg"], g["sar_peak_axis_true_deg"], c=g["wave_to_track_deg"],
                          cmap="coolwarm", vmin=0, vmax=90, **kw)
        axs[0, 2].scatter(g["nora3_hs"], g["sar_peak_to_band_mean"], c=g["wave_to_track_deg"], cmap="coolwarm",
                          vmin=0, vmax=90, **kw)
        sc2 = axs[1, 0].scatter(g["nora3_ff"], g["mean_sigma0_db"], c=g["incidence_deg"], cmap="viridis", **kw)
        axs[1, 1].scatter(g["nora3_hs"], g["mean_sigma0_db"], c=g["incidence_deg"], cmap="viridis", **kw)
        axs[1, 2].scatter(g["nora3_ff"], g["nora3_hs"], c=g["nora3_tp"], cmap="plasma", **kw)
    if len(ok):
        fig.colorbar(sc_, ax=axs[0, :], label="angle between NORA3 peak direction and satellite track [deg]\n"
                                                "(90 = range-travelling, best imaged)", shrink=0.8)
        fig.colorbar(sc2, ax=axs[1, :2], label="incidence angle [deg]", shrink=0.8)
    for ax, lim in ((axs[0, 0], (0, 1000)), (axs[0, 1], (0, 180))):
        ax.plot(lim, lim, "k--", lw=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
    axs[0, 0].set(xlabel="NORA3 wavelength at Tp [m]", ylabel="SAR peak wavelength [m]",
                  title=f"Wavelength (r={stats['wavelength'].get('r', np.nan):.2f})")
    axs[0, 1].set(xlabel="NORA3 peak direction mod 180 [deg]", ylabel="SAR peak axis [deg]",
                  title="Propagation axis (180° ambiguous)")
    axs[0, 2].set(xlabel="NORA3 Hs [m]", ylabel="SAR spectral peak / band mean", yscale="log",
                  title="Swell visibility vs Hs")
    axs[1, 0].set(xlabel="NORA3 10 m wind speed [m/s]", ylabel="patch mean sigma0 VV [dB]",
                  title=f"Backscatter vs wind (r={stats['corr_sigma0db_vs_wind'] or np.nan:.2f})")
    axs[1, 1].set(xlabel="NORA3 Hs [m]", ylabel="patch mean sigma0 VV [dB]",
                  title=f"Backscatter vs Hs (r={stats['corr_sigma0db_vs_hs'] or np.nan:.2f})")
    axs[1, 2].set(xlabel="NORA3 10 m wind speed [m/s]", ylabel="NORA3 Hs [m]",
                  title=f"Wind vs Hs in NORA3 (r={stats['corr_wind_vs_hs'] or np.nan:.2f}), colour = Tp")
    axs[0, 0].legend(loc="upper left")
    fig.suptitle(f"Sentinel-1 VV vs NORA3, {site['description']}, {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}: "
                 f"{len(ok)} scene-patch pairs")
    out = FIGURES / f"s1_batch_{tag}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    log.info("Saved %s", out)


if __name__ == "__main__":
    main()
