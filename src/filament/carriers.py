"""Carrier densities produced by a known intensity I(r, t).

The SiO2 units (density N0) are intact (g), excited to the conduction band (e) or
hold a trapped exciton (s), as fractions g + e + s = 1:

    intact  -> free     W/N0  + beta   I e      photo-ionisation + avalanche
    trapped -> free     Ws/N0 + beta_s I e      re-ionisation of the exciton [M04]
    free    -> trapped  1/tau_r
    trapped -> intact   1/tau_ste

Each arrow alone has a closed-form solution; one time step composes them
symmetrically (Strang), so densities stay positive and the number of sites is
conserved to rounding, whatever the time step (proofs/lean/Filament/Carriers.lean).

[C05] Eq. (6) is the case where the intact fraction is frozen at 1 and the trapped
electrons are forgotten (``Material.depletion = Material.ste = False``).
"""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .keldysh import RateTable


@njit(cache=True)
def _excite(source, target, w, b, dt):
    """source -> target at the rate (w + b*target)*source, exact over dt.

    source/(w + b*target) decays exponentially at the rate w + b*(source + target).
    """
    rate = w + b * target
    if source <= 0.0 or rate <= 0.0:
        return source, target
    decay = -(rate + b * source) * dt
    left = np.exp(decay)
    share = 1.0 / (rate + b * source * left)
    return source * left * (rate + b * source) * share, \
        target - source * rate * np.expm1(decay) * share


@njit(cache=True)
def _relax(g, e, s, trap, back, dt):
    """e -> s -> g at constant rates, exact over dt."""
    ee, es = np.exp(-trap * dt), np.exp(-back * dt)
    if abs(trap - back) > 1e-9 * trap:
        fed = trap * (es - ee) / (trap - back)
    else:
        fed = trap * dt * ee
    e1 = e * ee
    s1 = s * es + e * fed
    return g + (e - e1) + (s - s1), e1, s1


@njit(parallel=True, cache=True)
def _march(I, W, Ws, beta, beta_s, trap, back, dt, deplete, ste):
    """I, W, Ws on (r, t); W and Ws per site and per second. Returns (g, e, s)."""
    nr, nt = I.shape
    g, e, s = np.ones((nr, nt)), np.zeros((nr, nt)), np.zeros((nr, nt))
    for i in prange(nr):
        g0, e0, s0 = 1.0, 0.0, 0.0
        for j in range(nt - 1):
            mean_I = 0.5 * (I[i, j] + I[i, j + 1])
            w, b = 0.5 * (W[i, j] + W[i, j + 1]), beta * mean_I
            g0, e0, s0 = _relax(g0, e0, s0, trap, back, 0.5 * dt)
            if ste:
                ws, bs = 0.5 * (Ws[i, j] + Ws[i, j + 1]), beta_s * mean_I
                s0, e0 = _excite(s0, e0, ws, bs, 0.5 * dt)
            if deplete:
                g0, e0 = _excite(g0, e0, w, b, dt)
            else:
                growth = b * dt
                e0 = e0 * np.exp(growth) + w * dt * (np.expm1(growth) / growth if growth > 1e-12 else 1.0)
            if ste:
                s0, e0 = _excite(s0, e0, ws, bs, 0.5 * dt)
            g0, e0, s0 = _relax(g0, e0, s0, trap, back, 0.5 * dt)
            if not ste:      # trapped electrons are not followed
                g0, s0 = g0 + s0, 0.0
            if not deplete:
                g0 = 1.0
            g[i, j + 1], e[i, j + 1], s[i, j + 1] = g0, e0, s0
    return g, e, s


@dataclass
class Densities:
    free: np.ndarray              # Ne [m^-3]
    trapped: np.ndarray           # Ns [m^-3]
    ionisation_power: np.ndarray  # taken from the pulse by W and Ws [W/m^3]


class CarrierModel:
    def __init__(self, material, omega0, dt, avalanche=True):
        self.m, self.dt = material, dt
        self.rate = RateTable(omega0, material.gap, material.mass_keldysh,
                              material.beta_divisor)
        self.rate_ste = RateTable(omega0, material.ste_gap, material.mass_keldysh,
                                  material.beta_divisor)
        sigma = material.sigma(omega0) if avalanche else 0.0
        self.beta, self.beta_ste = sigma / material.gap, sigma / material.ste_gap

    def __call__(self, intensity):
        m = self.m
        N0 = m.site_density
        W = self.rate(intensity) / N0
        Ws = self.rate_ste(intensity) / N0 if m.ste else np.zeros((1, 1))
        g, e, s = _march(intensity, W, Ws, self.beta, self.beta_ste, 1 / m.tau_trap,
                         1 / m.ste_lifetime, self.dt, m.depletion or m.ste, m.ste)
        power = N0 * W * g * m.gap
        if m.ste:
            power += N0 * Ws * s * m.ste_gap
        return Densities(N0 * e, N0 * s, power)


def relax(free, trapped, delay, material):
    """Densities a time ``delay`` after the pulse, in closed form (I = 0).

    Lets the time window stay as short as the pulse whatever the probe delay.
    """
    if not material.ste:
        return free * np.exp(-delay / material.tau_trap), trapped
    _, e, s = _relax(0.0, 1.0, 0.0, 1 / material.tau_trap, 1 / material.ste_lifetime, delay)
    return free * e, free * s + trapped * np.exp(-delay / material.ste_lifetime)
