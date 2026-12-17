"""Compare one Sentinel-1 VV scene with NORA3 at the same hour.

Needs the scene files from scripts/fetch_sentinel1.py.
Usage:  uv run python scripts/sar_vs_nora3.py [--site breisundet] [--scene <name>]

Outputs
  data/processed/s1_<site>_<time>_sigma0_vv.tif    calibrated sigma0 on UTM 10 m grid
  data/raw/nora3_map_<site>_<time>.nc              NORA3 fields for the AOI at that hour
  data/processed/s1_<site>_<time>_spectra.json     peak wavelength/direction vs NORA3
  figures/s1_vs_nora3_<site>_<time>.png
"""

import argparse
import json
import logging

from wave_energy.config import load_config
from wave_energy.sar_compare import analyze_scene

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="breisundet")
    ap.add_argument("--scene", help="scene name (default: sites.<site>.sar.scene in config)")
    args = ap.parse_args()
    cfg = load_config()
    scene = args.scene or cfg["sites"][args.site]["sar"]["scene"]
    summary = analyze_scene(cfg, args.site, scene)
    for name, res in summary["patches"].items():
        print(name, json.dumps({k: (round(v, 1) if isinstance(v, float) else v)
                                for k, v in res.items() if k not in ("nora3", "patch_centre_utm")}))


if __name__ == "__main__":
    main()
