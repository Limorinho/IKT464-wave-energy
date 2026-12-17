"""Study-region geometry: UTM zone, area of interest and patch centres."""

import math

import numpy as np
from rasterio.warp import transform as warp_transform


def utm_epsg(lon: float, lat: float) -> int:
    zone = int(math.floor((lon + 180) / 6) + 1)
    return (32600 if lat >= 0 else 32700) + zone


def region_geometry(region: dict, ds_cfg: dict):
    """AOI box (lon/lat) and patch centres (UTM and lon/lat) for a region."""
    epsg = utm_epsg(region["lon"], region["lat"])
    (cx,), (cy,) = warp_transform("EPSG:4326", f"EPSG:{epsg}", [region["lon"]], [region["lat"]])
    n, sp = ds_cfg["grid"], ds_cfg["spacing_km"] * 1e3
    offs = (np.arange(n) - (n - 1) / 2) * sp
    centres = [(cx + dx, cy + dy) for dy in offs[::-1] for dx in offs]  # row-major, north first
    lons, lats = warp_transform(f"EPSG:{epsg}", "EPSG:4326", [c[0] for c in centres], [c[1] for c in centres])
    half = ds_cfg["region_half_km"] * 1e3
    bx, by = warp_transform(f"EPSG:{epsg}", "EPSG:4326", [cx - half, cx + half, cx - half, cx + half],
                            [cy - half, cy - half, cy + half, cy + half])
    aoi = [min(bx), min(by), max(bx), max(by)]
    return epsg, aoi, centres, list(zip(lats, lons))
