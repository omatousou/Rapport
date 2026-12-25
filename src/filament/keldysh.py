"""Keldysh photo-ionisation rate of a solid, [C05] Eqs. (7)-(8)."""

import numpy as np
from scipy.constants import c, e, epsilon_0, hbar, m_e
from scipy.special import dawsn, ellipe, ellipk

from .material import refractive_index


def adiabaticity(intensity, omega, gap, mass):
    """gamma = omega sqrt(m U)/(e E): no factor 2 for the solid formula ([CM07] Eq. 91)."""
    field = np.sqrt(2 * np.asarray(intensity, float)
                    / (refractive_index(omega) * c * epsilon_0))
    return omega * np.sqrt(mass * m_e * gap) / (e * np.maximum(field, 1e-300))


def keldysh_rate(intensity, omega, gap, mass, beta_divisor=4.0, n_sum=60):
    """W_PI(I) [m^-3 s^-1], intensity in W/m^2, gap in J, mass in m_e.

    beta_divisor: 4 in the text of [C05] and [CM07], and the only value giving
    beta -> 1 in the multiphoton limit; 2 in Keldysh (1965) and in the curve
    actually plotted in [C05] Fig. 2 (validation/couairon2005). W changes by 1.5.

    The square-root cusps are the channel closings: they belong to the formula.
    """
    g2 = adiabaticity(intensity, omega, gap, mass) ** 2
    Gamma, Xi = g2 / (1 + g2), 1 / (1 + g2)
    K1, E1, K2, E2 = ellipk(Gamma), ellipe(Gamma), ellipk(Xi), ellipe(Xi)

    alpha = np.pi * (K1 - E1) / E2
    beta = np.pi**2 / (beta_divisor * K2 * E2)
    x = 2 / np.pi * gap / (hbar * omega) * E2 / np.sqrt(Gamma)
    order = np.floor(x + 1)
    nu = order - x

    n = np.arange(n_sum).reshape((-1,) + (1,) * np.ndim(x))
    Q = np.sqrt(np.pi / (2 * K2)) * np.sum(
        np.exp(-n * alpha) * dawsn(np.sqrt(beta * (n + 2 * nu))), axis=0)
    prefactor = 2 * omega / (9 * np.pi) * (omega * mass * m_e / (hbar * np.sqrt(Gamma))) ** 1.5
    return prefactor * Q * np.exp(-alpha * order)


class RateTable:
    """keldysh_rate tabulated in log I."""

    def __init__(self, omega, gap, mass, beta_divisor=4.0, i_min=1e13, i_max=1e20, points=8192):
        self._x0, x1 = np.log(i_min), np.log(i_max)
        self._inv = (points - 1) / (x1 - self._x0)
        self._last = points - 2
        grid = np.exp(np.linspace(self._x0, x1, points))
        self._table = keldysh_rate(grid, omega, gap, mass, beta_divisor)
        self._i_min = i_min

    def __call__(self, intensity):
        s = (np.log(np.maximum(intensity, self._i_min)) - self._x0) * self._inv
        # NaN and inf come from overflowed trial steps, which the propagator rejects
        s = np.clip(np.nan_to_num(s, nan=0.0), 0.0, self._last + 1.0)
        i = np.minimum(s.astype(np.int32), self._last)
        s = s - i
        return self._table[i] * (1 - s) + self._table[i + 1] * s
