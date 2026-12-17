"""Build the Sentinel-1 + NORA3 dataset for all configured regions and the dataset period.

Resumable: scenes whose parquet already exists are skipped. Needs .env (CDSE login).
Usage:  uv run python scripts/build_dataset.py [--regions south_sn2 west_stad ...] [--workers 3] [--limit N]

Outputs: data/processed/dataset_<name>/<region>/<scene_tag>.{npz,parquet}
         data/processed/dataset_<name>/index.parquet   (all rows, rebuilt at the end)
         data/processed/dataset_<name>/scenes.csv      (search results per region)
"""

import argparse
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

from wave_energy import dataset
from wave_energy import sentinel1 as s1
from wave_energy.config import DATA_PROCESSED, load_config
from wave_energy.sar_compare import scene_time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
for noisy in ("rasterio", "wave_energy.sentinel1", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("build_dataset")


def main():
    cfg = load_config()
    ds_cfg, c1 = cfg["dataset"], cfg["sentinel1"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", nargs="+", default=list(cfg["regions"]))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, help="max scenes per region (for testing)")
    args = ap.parse_args()

    root = DATA_PROCESSED / f"dataset_{ds_cfg['name']}"
    root.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp(ds_cfg["end"]) + pd.Timedelta(days=1)
    jobs, searched = [], []
    for reg in args.regions:
        r = cfg["regions"][reg]
        sc = s1.search(c1["catalogue_url"], r["lon"], r["lat"], ds_cfg["start"], end, c1["product_filter"])
        sc = sc[sc.cog].reset_index(drop=True)
        # Some acquisitions exist twice in the catalogue (reprocessed, new product id,
        # start times a few ms apart). They map to the same output file, so keep one per
        # output tag; two workers writing the same file at once corrupts it.
        sc["tag"] = sc.name.map(lambda n: f"{scene_time(n):%Y%m%dT%H%M%S}_{n[:3]}")
        sc = sc.drop_duplicates(subset="tag").reset_index(drop=True)
        sc["region"] = reg
        searched.append(sc)
        if args.limit:
            sc = sc.head(args.limit)
        for row in sc.itertuples():
            tag = row.tag
            if (dataset.out_dir(ds_cfg, reg) / f"{tag}.parquet").exists():
                continue
            jobs.append((reg, row.name, row.orbit_direction))
        log.info("%s: %d scenes found", reg, len(sc))
    pd.concat(searched).to_csv(root / "scenes.csv", index=False)
    log.info("%d scene x region jobs to run", len(jobs))

    done = failed = 0
    # Processes, not threads: the netCDF4/HDF5 (OPeNDAP) and GDAL libraries are not
    # safe to drive concurrently from several threads of one process.
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(dataset.build_scene, cfg, reg, name, od): (reg, name) for reg, name, od in jobs}
        for f in as_completed(futs):
            reg, name = futs[f]
            try:
                df = f.result()
                done += 1
                log.info("[%d/%d] %s %s: %d ok / %d", done + failed, len(jobs), reg, name[17:32],
                         int((df["status"] == "ok").sum()), len(df))
            except Exception as exc:
                failed += 1
                log.exception("[%d/%d] FAILED %s %s", done + failed, len(jobs), reg, name)
                if "CDSE login failed" in str(exc):
                    # Do not keep hammering the login endpoint: stop and resume later.
                    log.error("Login refused by CDSE; cancelling remaining jobs. Re-run later to resume.")
                    pool.shutdown(wait=True, cancel_futures=True)
                    break

    idx = dataset.load_index(ds_cfg)
    if len(idx):
        idx.to_parquet(root / "index.parquet")
        ok = idx[idx.status == "ok"]
        log.info("index: %d rows, %d ok patches; per region: %s", len(idx), len(ok), ok.region.value_counts().to_dict())
    log.info("done=%d failed=%d", done, failed)


if __name__ == "__main__":
    main()
