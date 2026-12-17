"""Sentinel-1 IW GRD access (Copernicus Data Space) and basic SAR processing.

Processing chain for one scene:
  1. download only the VV measurement GeoTIFF plus annotation/calibration XML
  2. read a pixel window covering the area of interest
  3. radiometric calibration to sigma0 (linear) with the sigmaNought LUT
  4. warp to a regular UTM grid with per-pixel lon/lat interpolated from the
     annotation geolocation grid
  5. 2-D image spectrum of small sea patches -> dominant wavelength/direction

Known simplifications (flag in any report):
  - thermal noise removal is optional (noise_xml); without it dark, low-wind
    ocean and especially VH are biased high
  - geolocation from the annotation tie-point grid at ellipsoid height, which
    is fine over sea but not over terrain
  - SAR image spectra are not ocean wave spectra: the imaging is non-linear
    (velocity bunching, azimuth cut-off), so short azimuth-travelling waves can
    be invisible and the 180 degree direction ambiguity is not resolved.
"""

import fcntl
import json
import logging
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import requests
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform as warp_transform
from rasterio.windows import Window
from scipy.interpolate import RegularGridInterpolator, griddata, interp1d
from scipy.ndimage import gaussian_filter

from .config import ROOT

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Credentials and access
# --------------------------------------------------------------------------

def load_env(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines from .env into os.environ (without overriding)."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


TOKEN_CACHE = ROOT / ".cdse_token.json"  # git-ignored; shared by worker processes


def _token_request(token_url: str, data: dict) -> dict:
    r = requests.post(token_url, data={"client_id": "cdse-public", **data}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"CDSE login failed ({r.status_code}): {r.text[:200]}")
    tok = r.json()
    now = time.time()
    return {"access_token": tok["access_token"], "expires_at": now + tok.get("expires_in", 600),
            "refresh_token": tok.get("refresh_token"),
            "refresh_expires_at": now + tok.get("refresh_expires_in", 0)}


def get_token(token_url: str, min_valid_s: float = 180) -> str:
    """Access token, cached on disk and shared between processes.

    Re-uses a cached token while it has more than `min_valid_s` left, renews it
    with the refresh token when possible, and only sends the password when both
    have expired. CDSE blocks accounts that log in too often, so never request
    a fresh password login per scene.
    """
    TOKEN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(TOKEN_CACHE.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cache = json.loads(TOKEN_CACHE.read_text()) if TOKEN_CACHE.exists() else {}
        now = time.time()
        if cache.get("expires_at", 0) - now > min_valid_s:
            return cache["access_token"]
        if cache.get("refresh_token") and cache.get("refresh_expires_at", 0) - now > 60:
            try:
                cache = _token_request(token_url, {"grant_type": "refresh_token", "refresh_token": cache["refresh_token"]})
            except RuntimeError:
                cache = {}
        else:
            cache = {}
        if not cache:
            load_env()
            user, pw = os.environ.get("CDSE_USERNAME"), os.environ.get("CDSE_PASSWORD")
            if not user or not pw:
                raise RuntimeError("Set CDSE_USERNAME and CDSE_PASSWORD in .env (see .env.example)")
            data = {"grant_type": "password", "username": user, "password": pw}
            if os.environ.get("CDSE_TOTP"):
                data["totp"] = os.environ["CDSE_TOTP"]
            cache = _token_request(token_url, data)
            log.info("CDSE password login (token cached)")
        TOKEN_CACHE.write_text(json.dumps(cache))
        os.chmod(TOKEN_CACHE, 0o600)
        return cache["access_token"]


def catalogue_get(url: str, params: dict | None = None, attempts: int = 6) -> requests.Response:
    """GET on the CDSE catalogue with backoff on rate limiting (429) and server errors."""
    for attempt in range(attempts):
        r = requests.get(url, params=params, timeout=60)
        if r.status_code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
            r.raise_for_status()
            return r
        wait = int(r.headers.get("Retry-After", 0) or 0) or 10 * 2**attempt
        log.warning("Catalogue HTTP %d, retrying in %d s", r.status_code, wait)
        time.sleep(min(wait, 300))
    return r


def search(catalogue_url, lon, lat, start, end, product_filter="IW_GRDH") -> pd.DataFrame:
    """Sentinel-1 products intersecting a point in [start, end)."""
    flt = (
        f"Collection/Name eq 'SENTINEL-1' "
        f"and OData.CSC.Intersects(area=geography'SRID=4326;POINT({lon} {lat})') "
        f"and ContentDate/Start gt {pd.Timestamp(start):%Y-%m-%dT%H:%M:%S}.000Z "
        f"and ContentDate/Start lt {pd.Timestamp(end):%Y-%m-%dT%H:%M:%S}.000Z "
        f"and contains(Name,'{product_filter}')"
    )
    # The catalogue returns at most `page` products per request: page through
    # all of them (a year can hold several hundred products per point).
    page, products = 200, []
    while True:
        params = {"$filter": flt, "$top": page, "$skip": len(products), "$orderby": "ContentDate/Start asc",
                  "$expand": "Attributes"}
        r = catalogue_get(f"{catalogue_url}/Products", params=params)
        r.raise_for_status()
        batch = r.json()["value"]
        products += batch
        if len(batch) < page:
            break
    rows = []
    for p in products:
        attrs = {a["Name"]: a["Value"] for a in p["Attributes"]}
        rows.append({
            "name": p["Name"],
            "id": p["Id"],
            "start": pd.Timestamp(p["ContentDate"]["Start"]).tz_convert(None),
            "orbit_direction": attrs.get("orbitDirection"),
            "polarisations": attrs.get("polarisationChannels"),
            "size_mb": round(p["ContentLength"] / 1e6),
            "cog": p["Name"].endswith("_COG.SAFE"),
        })
    return pd.DataFrame(rows)


def product_id(catalogue_url: str, name: str) -> str:
    r = catalogue_get(f"{catalogue_url}/Products", params={"$filter": f"Name eq '{name}'"})
    r.raise_for_status()
    return r.json()["value"][0]["Id"]


def list_nodes(catalogue_url: str, pid: str, node_path: list[str]) -> list[dict]:
    path = "".join(f"/Nodes({n})" for n in node_path)
    r = catalogue_get(f"{catalogue_url}/Products({pid}){path}/Nodes")
    r.raise_for_status()
    return r.json()["result"]


def download_node(download_url: str, pid: str, node_path: list[str], out: Path, token: str, size: int | None = None) -> Path:
    """Download one file from inside a product. Skips files already complete."""
    if out.exists() and (size is None or out.stat().st_size == size):
        log.info("Exists, skipping %s", out.name)
        return out
    url = f"{download_url}/Products({pid})/" + "/".join(f"Nodes({n})" for n in node_path) + "/$value"
    headers = {"Authorization": f"Bearer {token}"}
    session = requests.Session()
    for attempt in range(6):
        # Follow redirects by hand: requests drops the auth header on cross-host redirects.
        r = session.get(url, headers=headers, allow_redirects=False, stream=True, timeout=120)
        while r.status_code in (301, 302, 303, 307):
            r = session.get(r.headers["Location"], headers=headers, allow_redirects=False, stream=True, timeout=120)
        if r.status_code not in (429, 502, 503, 504):
            break
        # Rate limited or temporarily unavailable: wait (Retry-After if given) and retry.
        wait = int(r.headers.get("Retry-After", 0) or 0) or 15 * 2**attempt
        log.warning("HTTP %d for %s, retrying in %d s", r.status_code, out.name, wait)
        time.sleep(min(wait, 300))
    r.raise_for_status()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(chunk_size=8 << 20):
            f.write(chunk)
    tmp.rename(out)
    log.info("Downloaded %s (%.0f MB)", out.name, out.stat().st_size / 1e6)
    return out


def gdal_remote_env(token: str) -> dict:
    """GDAL options for windowed reads of CDSE COGs over HTTP range requests."""
    return {
        "GDAL_HTTP_HEADERS": f"Authorization: Bearer {token}",
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_USE_HEAD": "NO",
        "GDAL_HTTP_MULTIRANGE": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "GDAL_HTTP_MAX_RETRY": "4",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_TIMEOUT": "120",
        "GDAL_HTTP_CONNECTTIMEOUT": "30",
    }


def scene_files(cfg_s1: dict, scene: str, out_dir: Path, pols=("vv",), download_measurement: bool = True) -> dict:
    """Annotation, calibration and noise XML (always downloaded, a few MB) and the
    measurement image per polarisation: a local file, or with
    download_measurement=False a /vsicurl/ URL to read windows remotely.

    Returns {"token": ..., "<pol>": {"annotation", "calibration", "noise", "measurement"}}.
    The token expires after ~10 min, so use remote URLs promptly.
    """
    cat = cfg_s1["catalogue_url"]
    pid = product_id(cat, scene)
    # The COG SAFE folder inside the product keeps the non-COG name.
    root = list_nodes(cat, pid, [])[0]["Name"]
    token = get_token(cfg_s1["token_url"])
    ann_nodes = list_nodes(cat, pid, [root, "annotation"])
    cal_nodes = list_nodes(cat, pid, [root, "annotation", "calibration"])
    meas_nodes = list_nodes(cat, pid, [root, "measurement"])
    out = {"token": token}
    for pol in pols:
        def pick(nodes, prefix="", suffix=".xml"):
            hits = [n for n in nodes if f"-{pol}-" in n["Name"] and n["Name"].startswith(prefix) and n["Name"].endswith(suffix)]
            if not hits:
                raise RuntimeError(f"No {prefix or 'annotation'} file for {pol} in {scene}")
            return hits[0]
        files = {}
        for kind, folder, node in (
            ("annotation", [root, "annotation"], pick([n for n in ann_nodes if n["Name"].startswith("s1")])),
            ("calibration", [root, "annotation", "calibration"], pick(cal_nodes, "calibration-")),
            ("noise", [root, "annotation", "calibration"], pick(cal_nodes, "noise-")),
        ):
            files[kind] = download_node(cfg_s1["download_url"], pid, folder + [node["Name"]],
                                        out_dir / "/".join(folder[1:]) / node["Name"], token,
                                        size=node.get("ContentLength") or None)
        meas = pick(meas_nodes, suffix=".tiff")
        if download_measurement:
            files["measurement"] = download_node(cfg_s1["download_url"], pid, [root, "measurement", meas["Name"]],
                                                 out_dir / "measurement" / meas["Name"], token,
                                                 size=meas.get("ContentLength") or None)
        else:
            files["measurement"] = (f"/vsicurl/{cfg_s1['download_url']}/Products({pid})/Nodes({root})"
                                    f"/Nodes(measurement)/Nodes({meas['Name']})/$value")
        out[pol] = files
    return out


def download_scene_files(cfg_s1: dict, scene: str, out_dir: Path, pol: str = "vv") -> dict:
    """Download measurement, annotation, calibration and noise files for one polarisation."""
    return scene_files(cfg_s1, scene, out_dir, pols=(pol,), download_measurement=True)[pol]


# --------------------------------------------------------------------------
# Annotation parsing
# --------------------------------------------------------------------------

def read_geolocation_grid(annotation_xml: Path) -> pd.DataFrame:
    root = ET.parse(annotation_xml).getroot()
    rows = [
        {k: float(p.find(k).text) for k in ("line", "pixel", "latitude", "longitude", "height", "incidenceAngle")}
        for p in root.iter("geolocationGridPoint")
    ]
    return pd.DataFrame(rows)


def read_sigma0_lut(calibration_xml: Path):
    """(lines, pixels, values[n_lines, n_pixels]) of the sigmaNought LUT."""
    root = ET.parse(calibration_xml).getroot()
    lines, pixels, values = [], None, []
    for v in root.iter("calibrationVector"):
        lines.append(int(v.find("line").text))
        px = np.array(v.find("pixel").text.split(), dtype=float)
        sig = np.array(v.find("sigmaNought").text.split(), dtype=float)
        if pixels is None:
            pixels = px
        elif not np.array_equal(px, pixels):
            sig = np.interp(pixels, px, sig)
        values.append(sig)
    return np.array(lines, dtype=float), pixels, np.vstack(values)


def noise_power(noise_xml: Path, row_idx, col_idx) -> np.ndarray:
    """Thermal noise power (DN^2 units) on a pixel window: range LUT x azimuth LUT.

    Handles IPF >= 2.9 annotation (noiseRangeVector + noiseAzimuthVector) and the
    older single noiseVector/noiseLut layout (range only).
    """
    root = ET.parse(noise_xml).getroot()
    vecs = list(root.iter("noiseRangeVector")) or list(root.iter("noiseVector"))
    lut_tag = "noiseRangeLut" if root.find(".//noiseRangeVector") is not None else "noiseLut"
    lines, rows = [], []
    for v in vecs:
        lines.append(int(v.find("line").text))
        px = np.array(v.find("pixel").text.split(), dtype=float)
        lut = np.array(v.find(lut_tag).text.split(), dtype=float)
        rows.append(np.interp(col_idx, px, lut))
    rng = interp1d(np.array(lines, dtype=float), np.vstack(rows), axis=0, bounds_error=False,
                   fill_value=(rows[0], rows[-1]))(row_idx)
    az = np.ones_like(rng)
    for v in root.iter("noiseAzimuthVector"):
        fa, la = int(v.find("firstAzimuthLine").text), int(v.find("lastAzimuthLine").text)
        fr, lr = int(v.find("firstRangeSample").text), int(v.find("lastRangeSample").text)
        lines_a = np.array(v.find("line").text.split(), dtype=float)
        lut_a = np.array(v.find("noiseAzimuthLut").text.split(), dtype=float)
        rmask = (row_idx >= fa) & (row_idx <= la)
        cmask = (col_idx >= fr) & (col_idx <= lr)
        if rmask.any() and cmask.any():
            az[np.ix_(rmask, cmask)] = np.interp(row_idx[rmask], lines_a, lut_a)[:, None]
    return rng * az


# --------------------------------------------------------------------------
# Calibrated, georeferenced crop
# --------------------------------------------------------------------------

def aoi_window(geo: pd.DataFrame, aoi, shape, pad=200) -> Window:
    """Pixel window covering a lon/lat box, from the geolocation tie points."""
    lon_min, lat_min, lon_max, lat_max = aoi
    lon_s, lat_s = np.meshgrid(np.linspace(lon_min, lon_max, 25), np.linspace(lat_min, lat_max, 25))
    pts = (geo["longitude"].values, geo["latitude"].values)
    rows = griddata(pts, geo["line"].values, (lon_s, lat_s), method="linear")
    cols = griddata(pts, geo["pixel"].values, (lon_s, lat_s), method="linear")
    if np.all(np.isnan(rows)):
        raise ValueError("AOI is outside the scene footprint")
    r0 = max(int(np.nanmin(rows)) - pad, 0)
    r1 = min(int(np.nanmax(rows)) + pad, shape[0])
    c0 = max(int(np.nanmin(cols)) - pad, 0)
    c1 = min(int(np.nanmax(cols)) + pad, shape[1])
    return Window(c0, r0, c1 - c0, r1 - r0)


SIGMA0_FLOOR = 1e-5  # -50 dB; noise-subtracted values at or below this are clipped (after multilooking)


def calibrated_crops(bands, annotation_xml, aoi, dst_epsg=32632, res=10.0, gdal_env=None, looks=1):
    """sigma0 (linear) for several polarisations on one regular UTM grid.

    `bands` is a list of (measurement, calibration_xml, noise_xml or None); the
    measurement can be a local path or a /vsicurl/ URL (pass `gdal_env`).
    All polarisations of a product share the same geometry and annotation grid.
    `looks` > 1 averages looks x looks output pixels (multilooking: less speckle,
    output resolution res * looks) before values are clipped at SIGMA0_FLOOR.
    Returns (array[n_bands, h, w], transform, crs, incidence[h, w], info).
    """
    geo = read_geolocation_grid(annotation_xml)
    sigmas, info = [], {"floored_fraction": []}
    with rasterio.Env(**(gdal_env or {})):
        for measurement, calibration_xml, noise_xml in bands:
            with rasterio.open(measurement) as src:
                win = aoi_window(geo, aoi, (src.height, src.width))
                dn = src.read(1, window=win).astype(np.float32)
            row_idx = np.arange(win.row_off, win.row_off + win.height)
            col_idx = np.arange(win.col_off, win.col_off + win.width)
            # sigma0 = (DN^2 - noise) / A^2, A interpolated bilinearly from the sparse LUT
            lut_lines, lut_pixels, lut = read_sigma0_lut(calibration_xml)
            along_px = np.vstack([np.interp(col_idx, lut_pixels, row) for row in lut])
            a = interp1d(lut_lines, along_px, axis=0, bounds_error=False, fill_value="extrapolate")(row_idx)
            power = dn.astype(np.float64) ** 2
            if noise_xml is not None:
                power = power - noise_power(noise_xml, row_idx, col_idx)
            # Keep noise-subtracted values unclipped (they can be slightly negative)
            # until after multilooking, so the clipping does not bias the averages.
            sigma0 = (power / a**2).astype(np.float32)
            sigma0[dn == 0] = np.nan  # no-data border
            sigmas.append(sigma0)

    # Incidence angle on the same window (for context and CMOD-type checks)
    inc = griddata((geo["line"], geo["pixel"]), geo["incidenceAngle"],
                   tuple(np.meshgrid(row_idx, col_idx, indexing="ij")), method="linear")

    # Per-pixel lon/lat from the tie-point grid (regular in line/pixel), used
    # as a geolocation array: more accurate than a global GCP polynomial.
    lon_px = _interp_tiepoints(geo, "longitude", row_idx, col_idx)
    lat_px = _interp_tiepoints(geo, "latitude", row_idx, col_idx)
    dst_crs = CRS.from_epsg(dst_epsg)
    lon_min, lat_min, lon_max, lat_max = aoi
    xs, ys = warp_transform("EPSG:4326", dst_crs, [lon_min, lon_max, lon_min, lon_max], [lat_min, lat_min, lat_max, lat_max])
    x0, x1 = np.floor(min(xs) / res) * res, np.ceil(max(xs) / res) * res
    y0, y1 = np.floor(min(ys) / res) * res, np.ceil(max(ys) / res) * res
    width, height = int((x1 - x0) / res), int((y1 - y0) / res)
    dst_transform = from_origin(x0, y1, res, res)

    out = np.full((len(sigmas), height, width), np.nan, dtype=np.float32)
    inc_out = np.full((height, width), np.nan, dtype=np.float32)
    for src_arr, dst_arr in [(sg, out[i]) for i, sg in enumerate(sigmas)] + [(inc.astype(np.float32), inc_out)]:
        reproject(
            source=src_arr, destination=dst_arr, src_geoloc_array=np.stack([lon_px, lat_px]),
            src_crs=CRS.from_epsg(4326), dst_transform=dst_transform, dst_crs=dst_crs,
            resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan,
        )
    if looks > 1:
        out, inc_out = block_mean(out, looks), block_mean(inc_out, looks)
        dst_transform = from_origin(x0, y1, res * looks, res * looks)
    for band in out:
        ok = np.isfinite(band)
        info["floored_fraction"].append(float((band[ok] <= SIGMA0_FLOOR).sum() / max(ok.sum(), 1)))
        band[ok] = np.maximum(band[ok], SIGMA0_FLOOR)
    return out, dst_transform, dst_crs, inc_out, info


def block_mean(a: np.ndarray, n: int) -> np.ndarray:
    """Mean over non-overlapping n x n blocks of the last two axes (NaN if any input is NaN)."""
    h, w = a.shape[-2] // n * n, a.shape[-1] // n * n
    a = a[..., :h, :w]
    return a.reshape(*a.shape[:-2], h // n, n, w // n, n).mean(axis=(-3, -1))


def calibrated_crop(measurement_tif, annotation_xml, calibration_xml, aoi, dst_epsg=32632, res=10.0, noise_xml=None):
    """Single-polarisation sigma0 (linear) on a regular UTM grid covering the AOI.

    Returns (array, transform, crs, incidence_angle_array).
    """
    out, tr, crs, inc, _ = calibrated_crops([(measurement_tif, calibration_xml, noise_xml)], annotation_xml, aoi,
                                            dst_epsg=dst_epsg, res=res)
    return out[0], tr, crs, inc


def _interp_tiepoints(geo: pd.DataFrame, field: str, rows, cols) -> np.ndarray:
    """Bilinear interpolation of a tie-point field onto every (row, col) of a window."""
    lines = np.unique(geo["line"].values)
    pixels = np.unique(geo["pixel"].values)
    if len(lines) * len(pixels) == len(geo):
        table = geo.pivot_table(index="line", columns="pixel", values=field).values
        interp = RegularGridInterpolator((lines, pixels), table, bounds_error=False, fill_value=None)
    else:  # irregular grid: fall back to scattered interpolation
        pts = np.c_[geo["line"].values, geo["pixel"].values]
        interp = lambda q: griddata(pts, geo[field].values, q, method="linear")  # noqa: E731
    # Evaluate on a coarse grid, then refine: the field is smooth at this scale
    step = 20
    r_c = np.unique(np.append(rows[::step], rows[-1]))
    c_c = np.unique(np.append(cols[::step], cols[-1]))
    R, C = np.meshgrid(r_c, c_c, indexing="ij")
    coarse = interp(np.c_[R.ravel(), C.ravel()]).reshape(R.shape)
    return RegularGridInterpolator((r_c, c_c), coarse)(tuple(np.meshgrid(rows, cols, indexing="ij")))


def save_geotiff(path: Path, arr, transform, crs, **tags) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="float32", crs=crs, transform=transform, nodata=np.nan, compress="deflate") as dst:
        dst.write(arr.astype(np.float32), 1)
        dst.update_tags(**{k: str(v) for k, v in tags.items()})


# --------------------------------------------------------------------------
# Image spectrum
# --------------------------------------------------------------------------

def grid_convergence_deg(lon, lat, crs) -> float:
    """Angle (deg, clockwise) from grid north to true north at a point."""
    xs, ys = warp_transform("EPSG:4326", crs, [lon, lon], [lat, lat + 0.01])
    return float(np.degrees(np.arctan2(xs[1] - xs[0], ys[1] - ys[0])))


def image_spectrum(patch, dx, lam_min=80.0, lam_max=1000.0, smooth=1.0):
    """2-D power spectrum of a sigma0 patch and its dominant wave component.

    `patch` is a north-up array (row 0 = north, x = east) with pixel size dx [m].
    Returns dict with kx, ky (rad/m, east/north), power, and the peak
    wavelength [m] and propagation axis bearing [deg, grid, 0-180, 180-deg
    ambiguous].
    """
    p = np.asarray(patch, dtype=float)
    if np.isnan(p).any():
        raise ValueError("patch contains NaN (land or no-data)")
    p = p / p.mean() - 1.0  # normalised intensity modulation
    ny, nx = p.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    A = np.c_[xx.ravel(), yy.ravel(), np.ones(xx.size)]
    p = p - (A @ np.linalg.lstsq(A, p.ravel(), rcond=None)[0]).reshape(p.shape)  # remove plane
    p = p * np.outer(np.hanning(ny), np.hanning(nx))

    spec = np.abs(np.fft.fftshift(np.fft.fft2(p))) ** 2
    kx = np.fft.fftshift(np.fft.fftfreq(nx, d=dx)) * 2 * np.pi
    ky = -np.fft.fftshift(np.fft.fftfreq(ny, d=dx)) * 2 * np.pi  # rows run southward
    KX, KY = np.meshgrid(kx, ky)
    k = np.hypot(KX, KY)
    band = (k >= 2 * np.pi / lam_max) & (k <= 2 * np.pi / lam_min)
    sm = gaussian_filter(spec, smooth) if smooth else spec
    masked = np.where(band, sm, 0.0)
    i, j = np.unravel_index(np.argmax(masked), masked.shape)
    kpx, kpy = KX[i, j], KY[i, j]
    return {
        "kx": kx, "ky": ky, "power": sm, "band": band,
        "peak_wavelength_m": float(2 * np.pi / np.hypot(kpx, kpy)),
        "peak_bearing_deg": float(np.degrees(np.arctan2(kpx, kpy)) % 180.0),
        "peak_to_band_mean": float(masked[i, j] / sm[band].mean()),
    }
