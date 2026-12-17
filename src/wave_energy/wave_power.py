"""Theoretical wave-energy flux per metre of wave crest.

Deep water:   P = rho * g^2 / (64 * pi) * Hs^2 * Te
Finite depth: P = E * cg,  E = rho * g * Hs^2 / 16,  cg evaluated at the
              energy period Te via the linear dispersion relation.

All functions return W/m. Te should be the energy period Tm-1,0 (NORA3 `tmp`).
"""

import numpy as np

RHO_SEAWATER = 1025.0  # kg/m^3
G = 9.81  # m/s^2


def deep_water_power(hs, te, rho=RHO_SEAWATER, g=G):
    """Mean energy flux [W/m] assuming deep water."""
    return rho * g**2 / (64 * np.pi) * np.asarray(hs) ** 2 * np.asarray(te)


def wavenumber(period, depth, g=G, tol=1e-10, max_iter=50):
    """Solve omega^2 = g k tanh(k h) for k [rad/m] by Newton iteration."""
    omega = 2 * np.pi / np.asarray(period, dtype=float)
    h = np.asarray(depth, dtype=float)
    k0 = omega**2 / g
    # Deep-water guess is too small in shallow water; start from the larger of
    # the deep and shallow-water limits so Newton converges monotonically.
    k = np.maximum(k0, omega / np.sqrt(g * h))
    for _ in range(max_iter):
        th = np.tanh(k * h)
        f = g * k * th - omega**2
        df = g * th + g * k * h * (1 - th**2)
        step = f / df
        k = k - step
        if np.all(np.abs(step) < tol * k):
            break
    return k


def group_velocity(period, depth, g=G):
    """Linear group velocity cg [m/s] at the given period and water depth."""
    k = wavenumber(period, depth, g)
    omega = 2 * np.pi / np.asarray(period, dtype=float)
    kh = k * np.asarray(depth, dtype=float)
    # 2kh/sinh(2kh) -> 0 in deep water; cap the argument to avoid overflow.
    n = 0.5 * (1 + 2 * kh / np.sinh(np.minimum(2 * kh, 700.0)))
    return n * omega / k


def finite_depth_power(hs, te, depth, rho=RHO_SEAWATER, g=G):
    """Mean energy flux [W/m] using finite-depth group velocity at Te."""
    energy = rho * g * np.asarray(hs) ** 2 / 16
    return energy * group_velocity(te, depth, g)


def is_deep_water(te, depth, g=G):
    """True where depth exceeds half the deep-water wavelength at Te."""
    wavelength = g * np.asarray(te) ** 2 / (2 * np.pi)
    return np.asarray(depth) > wavelength / 2
