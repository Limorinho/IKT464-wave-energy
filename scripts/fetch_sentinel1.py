"""Search Sentinel-1 scenes for a site and download the VV files of the configured scene.

Usage:
  uv run python scripts/fetch_sentinel1.py --list      # search only, no login needed
  uv run python scripts/fetch_sentinel1.py             # download configured scene (needs .env)

Outputs
  data/raw/sentinel1/<site>_scenes.csv                 search results
  data/raw/sentinel1/<scene>/measurement/*.tiff        VV image (~0.6 GB)
  data/raw/sentinel1/<scene>/annotation/**.xml         annotation, calibration, noise
"""

import argparse
import logging

import pandas as pd

from wave_energy import sentinel1 as s1
from wave_energy.config import DATA_RAW, load_config

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("fetch_sentinel1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="breisundet")
    ap.add_argument("--list", action="store_true", help="only search and list scenes")
    args = ap.parse_args()

    cfg = load_config()
    c1, site = cfg["sentinel1"], cfg["sites"][args.site]
    out_root = DATA_RAW / "sentinel1"

    end = pd.Timestamp(cfg["period"]["end"]) + pd.Timedelta(days=1)
    scenes = s1.search(c1["catalogue_url"], site["lon"], site["lat"], cfg["period"]["start"], end, c1["product_filter"])
    out_root.mkdir(parents=True, exist_ok=True)
    scenes.to_csv(out_root / f"{args.site}_scenes.csv", index=False)
    print(scenes[scenes.cog][["name", "start", "orbit_direction", "size_mb"]].to_string(index=False))
    if args.list:
        return

    scene = site["sar"]["scene"]
    paths = s1.download_scene_files(c1, scene, out_root / scene, pol=c1["polarisation"])
    for kind, p in paths.items():
        log.info("%-12s %s", kind, p.relative_to(DATA_RAW))


if __name__ == "__main__":
    main()
