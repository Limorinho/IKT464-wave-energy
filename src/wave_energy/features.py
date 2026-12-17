"""Hand-crafted features per Sentinel-1 patch, for the XGBoost / MLP baselines.

Only satellite information is used (no NORA3 values), so the features can be
compared fairly with the CNN later. Per patch (256 x 256 px at 20 m):
  - VV and VH brightness: mean of linear sigma0 in dB, std/percentiles of dB
  - texture: normalised intensity variance (speckle + wave modulation)
  - image spectrum of VV: share of variance in wavelength bands 100-200,
    200-400 and 400-800 m (swell shows up here), and the peak wavelength
  - cross-pol ratio VH - VV
  - incidence angle
  - quality flags: ships and platforms (CFAR detector), VH near the noise floor, and
    brightness steps at the joins between the IW sub-swaths (seams)
"""

import numpy as np

PIXEL_M = 20.0
BANDS_M = [(100, 200), (200, 400), (400, 800)]
BRIGHT_VV_DB = 0.0      # old ship rule (any VV pixel above 0 dB); kept only for the sensitivity test
# Ship detection: two-parameter CFAR (constant false alarm rate; El-Darymli et al. 2013). Each pixel is
# compared with the mean and standard deviation of the sea in a ring around it (outer window minus a
# guard window, so the target itself is not part of the background), in linear intensity.
CFAR_OUTER_PX = 41      # 820 m at 20 m pixels
CFAR_GUARD_PX = 11      # 220 m
CFAR_THRESHOLD = 20.0   # standard deviations above the local sea (calibrated on dataset v2, 2026-11-20)
NOISE_FLOOR_DB = -45.0  # VH pixels at or below this carry no signal
# Incidence angles [deg] where the IW sub-swaths are joined in the GRD image (IW1/IW2, IW2/IW3).
# Found empirically on dataset v2 (2026-11-10): straight steps cluster at these angles only.
SUBSWATH_JOINS_DEG = (36.0, 41.3)
SEAM_SEARCH_DEG = 0.3      # search the exact join position within +-0.3 deg of the nominal angle
SEAM_SIDE_DEG = 0.03       # compare mean brightness in strips this wide (~20 px) on each side of the line
SEAM_MIN_STEP_DB = 0.5     # flag when every quarter of the line shows a step above this ...
SEAM_MIN_AGREEMENT = 0.33  # ... and the weakest quarter is at least a third of the strongest


def _spectrum_features(db: np.ndarray) -> dict:
    lin = 10 ** (db / 10)
    x = lin / lin.mean() - 1
    x = x * np.outer(np.hanning(x.shape[0]), np.hanning(x.shape[1]))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(x))) ** 2
    n = x.shape[0]
    k = np.fft.fftshift(np.fft.fftfreq(n, d=PIXEL_M))
    KX, KY = np.meshgrid(k, k)
    lam = np.where((KX == 0) & (KY == 0), np.inf, 1 / np.hypot(KX, KY))
    total = spec[np.isfinite(lam) & (lam >= 2 * PIXEL_M * 1.25)].sum()
    out = {}
    for lo, hi in BANDS_M:
        out[f"vv_spec_{lo}_{hi}m"] = float(spec[(lam >= lo) & (lam < hi)].sum() / total)
    band = (lam >= 100) & (lam < 1000)
    i = np.argmax(np.where(band, spec, 0))
    out["vv_spec_peak_wavelength_m"] = float(lam.ravel()[i])
    out["vv_spec_peak_contrast"] = float(spec.ravel()[i] / spec[band].mean())
    return out


def _step_db(db, inc, a, rows=slice(None), w=SEAM_SIDE_DEG):
    """Brightness step [dB] across incidence angle a (far side minus near side), or NaN."""
    inc, lin = inc[rows], 10 ** (db[rows] / 10)
    lo, hi = lin[(inc >= a - w) & (inc < a)], lin[(inc >= a) & (inc < a + w)]
    if lo.size < 60 or hi.size < 60:
        return np.nan
    return float(10 * np.log10(max(hi.mean(), 1e-6) / max(lo.mean(), 1e-6)))


QUARTERS = [slice(0, 64), slice(64, 128), slice(128, 192), slice(192, None)]


def subswath_seam(vv_db: np.ndarray, inc: np.ndarray) -> dict:
    """Brightness step at an IW sub-swath join inside the patch, if there is one.

    The join is a straight line of constant incidence angle near 36.0 or 41.3 deg. The
    step across the line is measured separately in four quarters of the patch (along the
    line). An instrument seam is sharp and the same along the whole line, so the line
    position is chosen where the weakest quarter has the largest step with all quarters
    of the same sign. Natural edges (slicks, fronts) rarely follow a line of constant
    incidence over the whole patch, so they give one or two weak or opposite quarters.
    Returns the join angle, the step over the whole line, the weakest-quarter step and
    the agreement (weakest / strongest quarter).
    """
    best = {"seam_join_deg": np.nan, "seam_step_db": 0.0, "seam_min_quarter_db": 0.0, "seam_agreement": 0.0}
    for j in SUBSWATH_JOINS_DEG:
        lo, hi = max(j - SEAM_SEARCH_DEG, inc.min() + 0.04), min(j + SEAM_SEARCH_DEG, inc.max() - 0.04)
        if lo >= hi:
            continue
        if np.isnan(best["seam_join_deg"]):
            best["seam_join_deg"] = float(j)  # patch crosses this join (refined below if a step is found)
        for a in np.arange(lo, hi + 1e-9, 0.005):
            q = np.array([_step_db(vv_db, inc, a, r) for r in QUARTERS])
            q = q[np.isfinite(q)]
            if q.size < 3 or np.sign(q).min() != np.sign(q).max():
                continue
            weakest = float(np.abs(q).min())
            if weakest > best["seam_min_quarter_db"]:
                best.update(seam_join_deg=float(a), seam_step_db=float(np.nan_to_num(_step_db(vv_db, inc, a))),
                            seam_min_quarter_db=weakest, seam_agreement=weakest / float(np.abs(q).max()))
    best["seam_is_seam"] = bool(best["seam_min_quarter_db"] > SEAM_MIN_STEP_DB
                                and best["seam_agreement"] > SEAM_MIN_AGREEMENT)
    return best


def cfar_max_z(vv_db: np.ndarray) -> float:
    """Largest two-parameter CFAR statistic in the patch: max over pixels of (I - mean_bg) / std_bg.

    I is the linear VV intensity; mean_bg and std_bg are computed over a square ring (outer window
    minus guard window) around each pixel. A ship is a pixel far brighter than the local sea:
    max_z > CFAR_THRESHOLD."""
    from scipy.ndimage import uniform_filter

    lin = 10 ** (vv_db.astype(np.float64) / 10)

    def box_sum(a, n):
        return uniform_filter(a, n, mode="reflect") * n * n

    n = CFAR_OUTER_PX ** 2 - CFAR_GUARD_PX ** 2
    m = (box_sum(lin, CFAR_OUTER_PX) - box_sum(lin, CFAR_GUARD_PX)) / n
    m2 = (box_sum(lin * lin, CFAR_OUTER_PX) - box_sum(lin * lin, CFAR_GUARD_PX)) / n
    sd = np.sqrt(np.maximum(m2 - m * m, 1e-30))
    return float(((lin - m) / sd).max())


def patch_features(patch: np.ndarray) -> dict:
    """patch: float array [3, H, W] = (VV dB, VH dB, incidence deg)."""
    vv, vh, inc = (patch[i].astype(np.float64) for i in range(3))
    f = {}
    for name, db in (("vv", vv), ("vh", vh)):
        lin = 10 ** (db / 10)
        f[f"{name}_db_linmean"] = float(10 * np.log10(lin.mean()))
        f[f"{name}_db_std"] = float(db.std())
        for q in (10, 50, 90):
            f[f"{name}_db_p{q}"] = float(np.percentile(db, q))
        f[f"{name}_nvar"] = float(lin.var() / lin.mean() ** 2)
    f["vh_minus_vv_db"] = f["vh_db_linmean"] - f["vv_db_linmean"]
    f["incidence_deg"] = float(inc.mean())
    f.update(_spectrum_features(vv))
    f["n_bright_px"] = int((vv > BRIGHT_VV_DB).sum())
    f["ship_cfar_z"] = cfar_max_z(vv)
    f["vh_floor_frac"] = float((vh <= NOISE_FLOOR_DB).mean())
    f.update(subswath_seam(vv, inc))
    return f
