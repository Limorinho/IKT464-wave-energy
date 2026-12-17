"""Independent check of the trained models against the E39 buoy at Breisundet (2020-2025).

The models were trained on NORA3 labels in three open-sea regions. Here they are applied to
Sentinel-1 patches next to the Breisundet wave buoy, a location they have never seen, and the
estimated wave power is compared with the wave power computed from the buoy measurements.

The buoy sits in a strait between islands, so a 5.12 km patch centred on the buoy would contain
land. The patch is therefore placed in the nearest all-sea position: land is found as pixels that
are bright in the median of many radar images (land is bright in every image, the sea is not),
and the patch centre is the position closest to the buoy whose patch plus a buffer is free of land.

Stages (run in order; each one saves its output and can be rerun on its own):
  scenes     search Sentinel-1 IW GRDH (COG) over the buoy, 2020-2025
  landmask   median VV of a sample of images -> land mask, patch position, figure
  build      cut the patch from every image (same processing as the dataset: calibration,
             thermal noise removal, UTM grid, 2x2 multilook) -> patches.npz, patches.parquet
  buoy       buoy records 2020-2025 (MET Norway THREDDS) -> buoy_10min.parquet
  nora3      NORA3 at the patch cell and at the buoy cell, at each image time -> nora3.parquet
  evaluate   features, artefact flags, predictions of all models, comparison -> JSON, figure

Buoy wave power. The buoy reports Hm0, Tm01 and Tm02 but not the energy period Te = Tm-1,0 used
for the NORA3 labels. Te is estimated as buoy Tm01 x (NORA3 tmp / NORA3 tm1) at the buoy cell
and the same time, i.e. the spectral shape ratio comes from NORA3 and the period scale from the
buoy. A constant ratio (the 2020-2025 median) is reported as a sensitivity check.
Buoy values are the mean of the 10-minute records within +-1.5 h of the image time (the sea state
is taken as stable over 3 hours, as agreed with the supervisors); at least 9 of 18 records needed.

Usage:  PYTHONPATH=scripts uv run python scripts/buoy_validation.py <stage>
Outputs: data/processed/buoy_validation/, figures/buoy_validation_*.png
"""

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from rasterio.transform import rowcol
from rasterio.warp import transform as warp_transform

from wave_energy import sentinel1 as s1
from wave_energy.config import DATA_PROCESSED, DATA_RAW, FIGURES, load_config
from wave_energy.sar_compare import scene_time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
for noisy in ("rasterio", "wave_energy.sentinel1", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("buoy_validation")

OUT = DATA_PROCESSED / "buoy_validation"
EPSG = 32632                 # UTM 32N (buoy at 5.93 E)
LANDMASK_HALF_KM = 12        # area searched for the patch position
LAND_DB = -13.0              # median VV above this = land (open-sea median here is about -18 to -21 dB,
                             # land -12 to -3 dB; checked on the figure)
LAND_BUFFER_KM = 1.0         # land-free margin around the patch (bright coast, side lobes, sheltering)
WINDOW_H = 1.5               # +- hours of buoy records averaged around the image time


def site(cfg):
    s = cfg["sites"]["breisundet"]
    return s["lat"], s["lon"]


def buoy_xy(cfg):
    lat, lon = site(cfg)
    (x,), (y,) = warp_transform("EPSG:4326", f"EPSG:{EPSG}", [lon], [lat])
    return x, y


def aoi_around(x, y, half_m):
    lons, lats = warp_transform(f"EPSG:{EPSG}", "EPSG:4326", [x - half_m, x + half_m, x - half_m, x + half_m],
                                [y - half_m, y - half_m, y + half_m, y + half_m])
    return [min(lons), min(lats), max(lons), max(lats)]


def read_crop(cfg, scene, aoi):
    ds_cfg, c1 = cfg["dataset"], cfg["sentinel1"]
    pols = ds_cfg["pols"]
    files = s1.scene_files(c1, scene, DATA_RAW / "sentinel1" / scene, pols=pols, download_measurement=False)
    bands = [(files[p]["measurement"], files[p]["calibration"], files[p]["noise"]) for p in pols]
    return s1.calibrated_crops(bands, files[pols[0]]["annotation"], aoi, dst_epsg=EPSG, res=ds_cfg["res_m"],
                               gdal_env=s1.gdal_remote_env(files["token"]), looks=ds_cfg.get("looks", 1))


# ---------------------------------------------------------------- scenes
def stage_scenes(cfg):
    lat, lon = site(cfg)
    ds_cfg = cfg["dataset"]
    end = pd.Timestamp(ds_cfg["end"]) + pd.Timedelta(days=1)
    sc = s1.search(cfg["sentinel1"]["catalogue_url"], lon, lat, ds_cfg["start"], end, cfg["sentinel1"]["product_filter"])
    sc = sc[sc.cog].copy()
    sc["sar_time"] = sc.name.map(scene_time)
    sc["tag"] = sc.name.map(lambda n: f"{scene_time(n):%Y%m%dT%H%M%S}_{n[:3]}")
    sc = sc.drop_duplicates(subset="tag").sort_values("sar_time").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sc.to_csv(OUT / "scenes.csv", index=False)
    log.info("%d images over the buoy (%s)", len(sc), sc.orbit_direction.value_counts().to_dict())


# ---------------------------------------------------------------- landmask
def _crop_job(cfg, scene, aoi):
    sig, tr, _, inc, _ = read_crop(cfg, scene, aoi)
    return scene, 10 * np.log10(sig[0]), tr


def _landmask_stack(cfg, pick, aoi):
    stack, tr = [], None
    with ProcessPoolExecutor(4) as ex:
        futs = [ex.submit(_crop_job, cfg, s, aoi) for s in pick.name]
        for f in as_completed(futs):
            try:
                scene, vv, t = f.result()
            except Exception as exc:  # noqa: BLE001
                log.warning("crop failed: %s", exc)
                continue
            if tr is None:
                tr, shape = t, vv.shape
            if vv.shape == shape and t == tr:
                stack.append(vv)
    return np.stack(stack), tr


def stage_landmask(cfg, n_images=24):
    import matplotlib.pyplot as plt
    sc = pd.read_csv(OUT / "scenes.csv", parse_dates=["sar_time"])
    # A spread of images: every k-th image, both orbit directions
    pick = sc.iloc[np.linspace(0, len(sc) - 1, n_images).astype(int)]
    bx, by = buoy_xy(cfg)
    half = LANDMASK_HALF_KM * 1e3
    aoi = aoi_around(bx, by, half)
    cache = OUT / "landmask_stack.npz"
    if cache.exists():
        z = np.load(cache)
        from affine import Affine
        stack, tr = z["stack"], Affine(*z["transform"])
    else:
        stack, tr = _landmask_stack(cfg, pick, aoi)
        np.savez_compressed(cache, stack=stack.astype(np.float16), transform=np.array(tr)[:6])
    stack = stack.astype(np.float32)
    med = np.nanmedian(stack, 0)
    covered = np.isfinite(stack).sum(0)
    land = (med > LAND_DB) | (covered < 3)
    res = tr.a
    npx = cfg["dataset"]["patch_px"]
    half_px = npx // 2
    buf = int(round(LAND_BUFFER_KM * 1e3 / res))
    # Candidate centres every 5 pixels; keep those whose patch + buffer contains no land
    rows, cols = np.mgrid[half_px + buf: land.shape[0] - half_px - buf: 5, half_px + buf: land.shape[1] - half_px - buf: 5]
    br, bc = rowcol(tr, bx, by)
    best = None
    ii = np.cumsum(np.cumsum(np.pad(land.astype(int), ((1, 0), (1, 0))), 0), 1)  # integral image
    for r, c in zip(rows.ravel(), cols.ravel()):
        r0, r1, c0, c1 = r - half_px - buf, r + half_px + buf, c - half_px - buf, c + half_px + buf
        if ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]:
            continue
        dist = np.hypot(r - br, c - bc) * res
        if best is None or dist < best[0]:
            best = (dist, r, c)
    dist, r, c = best
    cx, cy = tr * (c + 0.5, r + 0.5)
    (clon,), (clat,) = warp_transform(f"EPSG:{EPSG}", "EPSG:4326", [cx], [cy])
    info = {"centre_x": float(cx), "centre_y": float(cy), "lat": float(clat), "lon": float(clon),
            "distance_to_buoy_km": round(float(dist) / 1e3, 2), "n_images_in_mask": int(len(stack)),
            "land_threshold_db": LAND_DB, "land_buffer_km": LAND_BUFFER_KM, "patch_km": npx * res / 1e3}
    (OUT / "patch_position.json").write_text(json.dumps(info, indent=2))
    np.savez_compressed(OUT / "landmask.npz", median_vv_db=med.astype(np.float32), land=land,
                        transform=np.array(tr)[:6])
    log.info("patch centre %.4f N %.4f E, %.2f km from the buoy", clat, clon, dist / 1e3)

    ext = [tr.c / 1e3, (tr.c + tr.a * med.shape[1]) / 1e3, (tr.f + tr.e * med.shape[0]) / 1e3, tr.f / 1e3]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6), constrained_layout=True)
    im = ax[0].imshow(med, extent=ext, cmap="gray", vmin=-25, vmax=0)
    fig.colorbar(im, ax=ax[0], label="median VV [dB]")
    ax[0].set_title(f"Median Sentinel-1 VV of {len(stack)} images")
    ax[1].imshow(land, extent=ext, cmap="Greys", vmin=0, vmax=1.4)
    ax[1].set_title(f"Land mask (median VV > {LAND_DB:.0f} dB) and chosen patch")
    for a in ax:
        h = npx * res / 2e3
        a.add_patch(plt.Rectangle((cx / 1e3 - h, cy / 1e3 - h), 2 * h, 2 * h, fill=False, ec="tab:orange", lw=2))
        a.plot(bx / 1e3, by / 1e3, "r^", ms=10, label="E39 buoy D")
        a.set_xlabel("UTM 32N easting [km]")
        a.set_ylabel("northing [km]")
        a.legend(loc="lower left")
    fig.savefig(FIGURES / "buoy_validation_patch_position.png", dpi=150)


# ---------------------------------------------------------------- buoy at image times
MIN_RECORDS = 9   # of the 18 ten-minute records in +-1.5 h


def buoy_at(times) -> pd.DataFrame:
    """Mean buoy Hm0, Tm01, Tm02 over +-WINDOW_H hours around each time (10-min records are
    time-stamped at the end of the 10-min sample, so the record centre is 5 min earlier).
    Records off station or with implausible values (fill values, Hm0 <= 0) are dropped first."""
    b = pd.read_parquet(OUT / "buoy_10min.parquet")
    b.index = b.index - pd.Timedelta(minutes=5)
    # Buoy on station (within ~1 km of its nominal position; it is moved for maintenance)
    on_station = ((b.latitude - 62.4456).abs() < 0.01) & ((b.longitude - 5.9300).abs() < 0.02)
    ok = on_station & (b.hm0 > 0) & (b.hm0 < 30) & (b.tm01 > 0) & (b.tm01 < 30) & (b.tm02 > 0)
    b = b.loc[ok, ["hm0", "tm01", "tm02"]].sort_index()
    w = pd.Timedelta(hours=WINDOW_H)
    rows = []
    for t in pd.to_datetime(times):
        x = b.loc[t - w: t + w]
        rows.append({"n_records": len(x), **x.mean().to_dict()} if len(x) else {"n_records": 0})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- build
def _build_job(cfg, scene, centre):
    cx, cy = centre
    npx = cfg["dataset"]["patch_px"]
    res = cfg["dataset"]["res_m"] * cfg["dataset"].get("looks", 1)
    aoi = aoi_around(cx, cy, npx * res / 2 + 1500)
    try:
        sig, tr, _, inc, info = read_crop(cfg, scene, aoi)
    except ValueError as exc:
        return scene, None, f"skipped: {exc}"
    r, c = rowcol(tr, cx, cy)
    half = npx // 2
    win = (slice(r - half, r + half), slice(c - half, c + half))
    stack = np.stack([sig[0][win], sig[1][win], inc[win]])
    if stack.shape[1:] != (npx, npx) or np.isnan(stack).any():
        return scene, None, "skipped: patch outside swath or no-data"
    db = 10 * np.log10(stack[:2])
    return scene, np.concatenate([db, stack[2:]]).astype(np.float16), "ok"


def stage_build(cfg, workers=3):
    sc = pd.read_csv(OUT / "scenes.csv", parse_dates=["sar_time"])
    # Only images taken while the buoy was recording (Jan 2020 - Apr 2024, with service gaps)
    sc = sc[buoy_at(sc.sar_time).n_records.to_numpy() >= MIN_RECORDS]
    pos = json.loads((OUT / "patch_position.json").read_text())
    centre = (pos["centre_x"], pos["centre_y"])
    part = OUT / "build_rows.parquet"
    done = pd.read_parquet(part) if part.exists() else pd.DataFrame(columns=["name", "status"])
    pdir = OUT / "patches"
    pdir.mkdir(exist_ok=True)
    todo = [s for s in sc.name if s not in set(done.name)]
    log.info("%d images to process (%d done)", len(todo), len(done))
    rows = [done]
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(_build_job, cfg, s, centre): s for s in todo}
        for k, f in enumerate(as_completed(futs)):
            s = futs[f]
            try:
                _, patch, status = f.result()
            except Exception as exc:  # noqa: BLE001
                log.warning("%s failed: %s", s, repr(exc)[:200])
                if "credentials" in str(exc).lower() or "401" in str(exc):
                    raise
                continue
            if patch is not None:
                np.save(pdir / f"{s[:-5]}.npy", patch)
            rows.append(pd.DataFrame([{"name": s, "status": status}]))
            if k % 25 == 0:
                pd.concat(rows, ignore_index=True).to_parquet(part)
                log.info("%d / %d", k + 1, len(todo))
    pd.concat(rows, ignore_index=True).to_parquet(part)
    b = pd.read_parquet(part)
    log.info("build done: %s", b.status.str.slice(0, 30).value_counts().to_dict())


# ---------------------------------------------------------------- buoy
def stage_buoy(cfg):
    import xarray as xr
    import time

    import requests
    tmpl = cfg["sites"]["breisundet"]["buoy"]["url_template"]
    path = OUT / "buoy_10min.parquet"
    have = pd.read_parquet(path) if path.exists() else None
    done = set(have.index.to_period("M").astype(str)) if have is not None else set()
    parts, missing = ([have] if have is not None else []), []
    for m in pd.date_range(cfg["dataset"]["start"], cfg["dataset"]["end"], freq="MS"):
        if f"{m:%Y-%m}" in done:
            continue
        url = tmpl.format(date=m)
        for attempt in range(6):
            # Check the file first: 404 = no file that month, 429 = rate limit (wait and retry)
            code = requests.head(url.replace("/dodsC/", "/fileServer/"), timeout=60).status_code
            if code != 429:
                break
            time.sleep(30 * 2 ** attempt)
        if code == 404:
            missing.append(f"{m:%Y-%m}")
            log.info("%s: no buoy file", f"{m:%Y-%m}")
            continue
        with xr.open_dataset(url) as ds:
            ds = ds.rename({v: v.lower() for v in ds.data_vars})
            keep = [v for v in ("hm0", "tm01", "tm02", "tp", "mdir", "latitude", "longitude") if v in ds]
            df = ds[keep].to_dataframe()
        parts.append(df)
        log.info("%s: %d records", f"{m:%Y-%m}", len(df))
        time.sleep(2)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    df.to_parquet(path)
    (OUT / "buoy_missing_months.json").write_text(json.dumps(missing))


# ---------------------------------------------------------------- nora3
NORA3_VARS = ["hs", "tmp", "tm1", "tm2", "tp", "hs_swell", "ff", "Pdir"]


def stage_nora3(cfg):
    """NORA3 at the patch cell and the buoy cell for the two hours around each image time
    (one small OPeNDAP request per image)."""
    import requests
    from wave_energy import nora3, nora3_cache
    tmpl = cfg["nora3"]["url_template"]
    sc = pd.read_csv(OUT / "scenes.csv", parse_dates=["sar_time"])
    sc = sc[buoy_at(sc.sar_time).n_records.to_numpy() >= MIN_RECORDS]   # same images as the build
    pos = json.loads((OUT / "patch_position.json").read_text())
    grid = nora3.load_grid(tmpl, pd.Timestamp(cfg["dataset"]["start"]))
    sea = np.isfinite(grid.model_depth.values) & (grid.model_depth.values > 0)
    lat, lon = site(cfg)
    cells = {}
    for name, (la, lo) in {"patch": (pos["lat"], pos["lon"]), "buoy": (lat, lon)}.items():
        d = np.where(sea, nora3.haversine_km(la, lo, grid.latitude.values, grid.longitude.values), np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        cells[name] = (int(i), int(j), float(d[i, j]), float(grid.model_depth.values[i, j]))
    (OUT / "nora3_cells.json").write_text(json.dumps(cells, indent=2))
    r0, r1 = min(c[0] for c in cells.values()), max(c[0] for c in cells.values())
    c0, c1 = min(c[1] for c in cells.values()), max(c[1] for c in cells.values())
    path = OUT / "nora3.parquet"
    have = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["name"])
    rows = [have]
    todo = sc[~sc.name.isin(set(have.name))]
    log.info("NORA3 for %d images", len(todo))
    for k, s in enumerate(todo.itertuples()):
        t0 = s.sar_time.floor("h")
        h0 = t0.hour
        h1 = min(h0 + 1, 23)
        url = nora3.day_url(tmpl, t0) + ".ascii"
        q = ",".join(f"{v}[{h0}:1:{h1}][{r0}:1:{r1}][{c0}:1:{c1}]" for v in NORA3_VARS)
        for attempt in range(6):
            try:
                r = requests.get(f"{url}?{q}", timeout=120)
                if r.status_code == 200:
                    arr = nora3_cache.parse_dap_ascii(r.text)
                    if all(v in arr for v in NORA3_VARS):
                        break
                wait = 30 * 2 ** attempt
            except requests.RequestException:
                wait = 30 * 2 ** attempt
            log.warning("NORA3 retry %d for %s", attempt + 1, s.name)
            import time
            time.sleep(wait)
        else:
            raise RuntimeError(f"NORA3 failed for {s.sar_time}")
        # Second hour: next day's file if the image is in hour 23
        if h0 == 23:
            url2 = nora3.day_url(tmpl, t0 + pd.Timedelta(hours=1)) + ".ascii"
            q2 = ",".join(f"{v}[0:1:0][{r0}:1:{r1}][{c0}:1:{c1}]" for v in NORA3_VARS)
            arr2 = nora3_cache.parse_dap_ascii(requests.get(f"{url2}?{q2}", timeout=120).text)
            arr = {v: np.concatenate([arr[v][:1], arr2[v]]) for v in NORA3_VARS}
        w = (s.sar_time - t0) / pd.Timedelta(hours=1)
        row = {"name": s.name, "sar_time": s.sar_time}
        for cname, (i, j, dist, depth) in cells.items():
            row[f"n3_{cname}_cell_km"], row[f"n3_{cname}_depth"] = dist, depth
            for v in NORA3_VARS:
                a0, a1 = arr[v][0, i - r0, j - c0], arr[v][-1, i - r0, j - c0]
                if v == "Pdir":
                    val = (a0 + w * ((a1 - a0 + 180) % 360 - 180)) % 360
                else:
                    val = (1 - w) * a0 + w * a1
                row[f"n3_{cname}_{v}"] = np.nan if abs(val) > 1e6 else float(val)
        rows.append(pd.DataFrame([row]))
        if k % 50 == 0:
            pd.concat(rows, ignore_index=True).to_parquet(path)
            log.info("NORA3 %d / %d", k + 1, len(todo))
    pd.concat(rows, ignore_index=True).to_parquet(path)


# ---------------------------------------------------------------- evaluate
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["scenes", "landmask", "build", "buoy", "nora3", "evaluate"])
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "evaluate":
        from buoy_validation_eval import evaluate
        evaluate(cfg, OUT)
    else:
        {"scenes": stage_scenes, "landmask": stage_landmask, "buoy": stage_buoy, "nora3": stage_nora3,
         "build": lambda c: stage_build(c, args.workers)}[args.stage](cfg)


if __name__ == "__main__":
    main()
