import numpy as np
import pytest

from wave_energy.wave_power import (
    G,
    RHO_SEAWATER,
    deep_water_power,
    finite_depth_power,
    group_velocity,
    is_deep_water,
    wavenumber,
)

COEFF = RHO_SEAWATER * G**2 / (64 * np.pi)  # ~490.6 W/(m^3 s)


def test_deep_water_coefficient():
    assert COEFF == pytest.approx(490.6, abs=0.1)
    assert deep_water_power(1.0, 1.0) == pytest.approx(COEFF)


def test_deep_water_reference_values():
    # Hs = 2 m, Te = 10 s  ->  ~19.6 kW/m
    assert deep_water_power(2.0, 10.0) / 1e3 == pytest.approx(19.62, abs=0.01)
    # Energetic North Atlantic sea state: Hs = 5 m, Te = 12 s -> ~147 kW/m
    assert deep_water_power(5.0, 12.0) / 1e3 == pytest.approx(147.2, abs=0.1)


def test_scaling():
    assert deep_water_power(4.0, 8.0) == pytest.approx(4 * deep_water_power(2.0, 8.0))
    assert deep_water_power(2.0, 16.0) == pytest.approx(2 * deep_water_power(2.0, 8.0))


def test_dispersion_limits():
    T = 10.0
    # Deep water: k -> omega^2 / g
    assert wavenumber(T, 5000.0) == pytest.approx((2 * np.pi / T) ** 2 / G, rel=1e-9)
    # Shallow water: cg -> sqrt(g h)
    assert group_velocity(T, 0.1) == pytest.approx(np.sqrt(G * 0.1), rel=1e-2)
    # Dispersion relation is satisfied at intermediate depth
    k = wavenumber(T, 30.0)
    assert G * k * np.tanh(k * 30.0) == pytest.approx((2 * np.pi / T) ** 2, rel=1e-9)


def test_finite_depth_matches_deep_water_in_deep_water():
    hs, te = np.array([1.0, 3.0, 6.0]), np.array([6.0, 10.0, 14.0])
    np.testing.assert_allclose(finite_depth_power(hs, te, 5000.0), deep_water_power(hs, te), rtol=1e-6)


def test_deep_water_criterion():
    # Te = 10 s -> deep-water wavelength ~156 m, threshold ~78 m
    assert is_deep_water(10.0, 100.0)
    assert not is_deep_water(10.0, 50.0)
