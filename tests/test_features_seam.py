"""Sub-swath seam detection on synthetic patches."""

import numpy as np

from wave_energy.features import subswath_seam


def _patch(step_db: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    # incidence increases left to right across a join at 41.3 deg (iso-incidence lines are columns)
    inc = np.tile(np.linspace(41.1, 41.5, 256), (256, 1))
    lin = 10 ** (-20 / 10) * rng.exponential(1.0, (256, 256))   # speckled sea at -20 dB
    lin[inc >= 41.3] *= 10 ** (step_db / 10)
    return 10 * np.log10(lin), inc


def test_seam_found():
    vv, inc = _patch(-5.0)
    s = subswath_seam(vv, inc)
    assert s["seam_is_seam"]
    assert abs(s["seam_join_deg"] - 41.3) < 0.02
    assert -5.8 < s["seam_step_db"] < -4.2


def test_no_seam_on_uniform_sea():
    vv, inc = _patch(0.0)
    s = subswath_seam(vv, inc)
    assert not s["seam_is_seam"]
    assert s["seam_min_quarter_db"] < 0.3


def test_patch_without_join():
    vv, _ = _patch(0.0)
    inc = np.tile(np.linspace(38.0, 38.4, 256), (256, 1))
    s = subswath_seam(vv, inc)
    assert np.isnan(s["seam_join_deg"]) and not s["seam_is_seam"]


def test_edge_in_part_of_patch_is_not_a_seam():
    # A natural edge along the join line in only the top half of the patch
    vv, inc = _patch(0.0, seed=1)
    vv[:128][inc[:128] >= 41.3] -= 5.0
    assert not subswath_seam(vv, inc)["seam_is_seam"]


def test_cfar_finds_point_target_not_speckle():
    from wave_energy.features import CFAR_THRESHOLD, cfar_max_z
    rng = np.random.default_rng(3)
    lin = 10 ** (-25 / 10) * rng.gamma(4.0, 0.25, (256, 256))      # 4-look speckle, calm sea at -25 dB
    sea = 10 * np.log10(lin)
    assert cfar_max_z(sea) < CFAR_THRESHOLD
    ship = sea.copy()
    ship[120:123, 80:82] = -5.0                                     # small bright metal target
    assert cfar_max_z(ship) > CFAR_THRESHOLD
