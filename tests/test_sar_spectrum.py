import numpy as np
import pytest

from wave_energy.sentinel1 import image_spectrum


def synthetic_swell(wavelength, bearing_deg, n=400, dx=10.0, noise=0.3, seed=0):
    """North-up sigma0-like field with a plane wave travelling towards `bearing_deg`."""
    rng = np.random.default_rng(seed)
    x = np.arange(n) * dx
    y = (n - 1 - np.arange(n)) * dx  # row 0 = north
    X, Y = np.meshgrid(x, y)
    th = np.radians(bearing_deg)
    k = 2 * np.pi / wavelength
    phase = k * (np.sin(th) * X + np.cos(th) * Y)
    speckle = rng.exponential(1.0, size=X.shape) ** noise
    return (1 + 0.3 * np.cos(phase)) * speckle


@pytest.mark.parametrize("lam, bearing", [(300.0, 60.0), (200.0, 135.0), (400.0, 10.0)])
def test_recovers_wavelength_and_axis(lam, bearing):
    res = image_spectrum(synthetic_swell(lam, bearing), dx=10.0)
    # Frequency resolution of a 4 km patch is coarse: allow one bin (~5-10 %)
    assert res["peak_wavelength_m"] == pytest.approx(lam, rel=0.1)
    diff = (res["peak_bearing_deg"] - bearing % 180 + 90) % 180 - 90
    assert abs(diff) < 6


def test_rejects_nan_patch():
    p = synthetic_swell(300, 45)
    p[0, 0] = np.nan
    with pytest.raises(ValueError):
        image_spectrum(p, dx=10.0)


def test_block_mean():
    from wave_energy.sentinel1 import block_mean
    a = np.arange(16, dtype=float).reshape(4, 4)
    np.testing.assert_allclose(block_mean(a, 2), [[2.5, 4.5], [10.5, 12.5]])
    assert block_mean(np.zeros((3, 5, 7)), 2).shape == (3, 2, 3)
