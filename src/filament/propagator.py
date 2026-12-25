"""Unidirectional envelope equation, [C05] Eqs. (2) and (4).

    U dE/dz = i[ lap/2k + (U + L/2k) L ] E + N(E)

    N = i k0 n2 T^2 [(1-fR) I + fR R*I] E  - sigma/2 (1 + i w0 tau_c) rho E
        - T/2 (W U_i / I) E

The state is a(kappa, Omega), scaled so that sum |a|^2 is the energy in joules.
The linear part is a pure phase, applied exactly; the rest is integrated by the
embedded Runge-Kutta 4(3) pair in the interaction picture (Balac & Mahe 2013),
which gives fourth order in z, an error estimate, and four evaluations of N per
step.
"""

from dataclasses import dataclass, field

import os
from functools import partial

import numpy as np
from scipy import fft as _fft
from scipy.constants import c, e, hbar

from . import material as mat
from .carriers import CarrierModel
from .grids import RadialGrid, TimeGrid

_workers = os.cpu_count() or 1
fft, ifft = (partial(f, workers=_workers) for f in (_fft.fft, _fft.ifft))
rfft, irfft = (partial(f, workers=_workers) for f in (_fft.rfft, _fft.irfft))

ALL_TERMS = frozenset({
    "kerr", "shock", "ionisation_loss", "avalanche",
    "plasma_absorption", "plasma_defocusing", "ste_index",
})


@dataclass(frozen=True)
class Numerics:
    n_r: int = 256
    radius: float = 50e-6        # radial box [m]
    n_t: int = 1024
    half_window: float = 500e-15  # time box is [-half_window, half_window) [s]
    tolerance: float = 1e-5      # relative local error per step
    first_step: float = 1e-7
    max_step: float = 5e-6
    absorber: float = 0.15       # outer fraction of the box that absorbs


def _taper(x, start, stop):
    """1 for x <= start, 0 for x >= stop, C1 in between."""
    s = np.clip((x - start) / (stop - start), 0, 1)
    return np.cos(np.pi / 2 * s) ** 2


@dataclass
class Source:
    """N(E) and the local quantities computed on the way."""

    spectrum: object
    intensity: object
    densities: object
    losses: dict = field(default_factory=dict)  # dJ/dz by channel [J/m]


class Propagator:
    def __init__(self, pulse, material, numerics=Numerics(), terms=ALL_TERMS):
        unknown = set(terms) - ALL_TERMS
        if unknown:
            raise ValueError(f"unknown terms: {sorted(unknown)}")
        self.pulse, self.material, self.num, self.terms = pulse, material, numerics, terms
        self.time = TimeGrid(numerics.n_t, numerics.half_window)
        self.radial = RadialGrid(numerics.n_r, numerics.radius)
        self._build_linear()
        self._build_nonlinear()

    # ---- set-up --------------------------------------------------------------
    def _build_linear(self):
        w0, Omega = self.pulse.omega0, self.time.Omega
        k, k1 = mat.wavenumber(w0), mat.group_slowness(w0)
        w_lo, w_hi = (2 * np.pi * c / lam for lam in mat.SELLMEIER_BAND[::-1])
        omega = np.clip(w0 + Omega, w_lo, w_hi)
        shock = "shock" in self.terms

        U = 1 + (omega - w0) * k1 / k if shock else np.ones_like(omega)
        T = omega / w0 if shock else np.ones_like(omega)
        L = mat.wavenumber(omega) - k - k1 * (omega - w0)
        kappa2 = self.radial.kappa[:, None] ** 2
        self.phase = -kappa2 / (2 * k * U) + L + L**2 / (2 * k * U)

        # Applied once to each source term, never to the field: the result does not
        # depend on the number of steps.
        nyquist = np.pi / self.time.dt
        band = (_taper(np.abs(Omega), 0.85 * nyquist, nyquist)
                * _taper(w0 + Omega, 0.9 * w_hi, w_hi)
                * _taper(-(w0 + Omega), -1.5 * w_lo, -w_lo))
        self.weight_kerr = 1j * band * T**2 / U
        self.weight_plasma = band / U
        self.weight_ion = band * T / U
        kmax = self.radial.kappa[-1]
        self.keep_kappa = _taper(self.radial.kappa, 0.85 * kmax, kmax)[:, None]

    def _build_nonlinear(self):
        m, w0, tg = self.material, self.pulse.omega0, self.time
        k0, n0 = w0 / c, mat.refractive_index(w0)
        self.k0n2 = k0 * m.n2 if "kerr" in self.terms else 0.0
        w = 2 * np.pi * np.fft.rfftfreq(tg.n, tg.dt)
        rate2 = m.raman_decay**-2 + m.raman_period**-2
        self.raman = rate2 / ((1 / m.raman_decay + 1j * w) ** 2 + m.raman_period**-2)

        sigma = m.sigma(w0)
        self.absorption = sigma if "plasma_absorption" in self.terms else 0.0
        defocus = sigma * w0 * m.tau_c if "plasma_defocusing" in self.terms else 0.0
        self.plasma = -0.5 * (self.absorption + 1j * defocus)
        self.ste_index = 0.0
        if m.ste and "ste_index" in self.terms:
            w_tr = m.ste_line_eV * e / hbar
            lorentz = w0**2 / (w_tr**2 - w0**2)
            self.ste_index = k0 * lorentz / (2 * n0 * mat.critical_density(w0))
        self.carriers = CarrierModel(m, w0, tg.dt, avalanche="avalanche" in self.terms)

        rel = self.radial.r / self.num.radius
        strength = 3e5  # 1/m, on the field: e^-3 over 10 um at the wall
        edge = 1 - self.num.absorber
        eta = strength * np.clip((rel - edge) / max(self.num.absorber, 1e-9), 0, 1) ** 2
        self.eta = eta[:, None]
        self._scale = np.sqrt(self.radial.weights * tg.dt)[:, None]

    # ---- representations -----------------------------------------------------
    def to_spectrum(self, envelope):
        """E(r, t) -> a(kappa, Omega)."""
        return self.radial.transform(fft(envelope * self._scale, axis=1, norm="ortho"))

    def to_field(self, a):
        """a(kappa, Omega) -> E(r, t)."""
        return ifft(self.radial.transform(a), axis=1, norm="ortho") / self._scale

    def initial_state(self):
        return self.to_spectrum(self.pulse.envelope(self.radial.r, self.time.t))

    # ---- right-hand side -----------------------------------------------------
    def source(self, a, want_losses=False):
        m = self.material
        u = ifft(self.radial.transform(a), axis=1, norm="ortho")  # scaled field
        power = u.real**2 + u.imag**2                             # energy per cell
        intensity = power / self._scale**2
        rho = self.carriers(intensity)

        delayed = irfft(rfft(intensity, axis=1) * self.raman, n=self.time.n, axis=1)
        response = (1 - m.raman_fraction) * intensity + m.raman_fraction * delayed
        linear_in_u = self.plasma * rho.free - self.eta
        if self.ste_index:
            linear_in_u = linear_in_u + 1j * self.ste_index * rho.trapped

        # (r, Omega): operators of Omega first, then the Hankel transform
        total = self.weight_kerr * fft(self.k0n2 * response * u, axis=1, norm="ortho")
        total += self.weight_plasma * fft(linear_in_u * u, axis=1, norm="ortho")
        if "ionisation_loss" in self.terms:
            # I in the denominator: the ratio tends to 0 with I (W ~ I^6)
            ion = rho.ionisation_power / np.maximum(intensity, 1e6)
            total += self.weight_ion * fft(-0.5 * ion * u, axis=1, norm="ortho")
        out = Source(self.keep_kappa * self.radial.transform(total), intensity, rho)
        if want_losses:
            out.losses = {
                "plasma": float(np.sum(self.absorption * rho.free * power)),
                "ionisation": float(np.sum(ion * power)) if "ionisation_loss" in self.terms else 0.0,
                "box": float(np.sum(2 * self.eta * power)),
            }
        return out

    # ---- integration ---------------------------------------------------------
    def steps(self, z_end, stops=(), a=None):
        """Yield (z, a, Source) after every accepted step, landing on every stop.

        ``self.lost`` holds the energy removed so far, by channel [J].
        """
        self.lost = dict.fromkeys(("plasma", "ionisation", "box"), 0.0)
        z, h, tol = 0.0, self.num.first_step, self.num.tolerance
        targets = sorted({float(s) for s in stops if 0 < s < z_end} | {float(z_end)})
        a = self.initial_state() if a is None else a
        now = self.source(a, want_losses=True)
        yield z, a, now
        half, h_of_half = None, None
        norm = float(np.sqrt(np.sum(np.abs(a) ** 2)))
        while targets:
            gap = targets[0] - z
            step = gap if gap <= h * 1.0001 else min(h, gap / 2) if gap < 2 * h else h
            if step != h_of_half:
                half, h_of_half = np.exp(0.5j * step * self.phase), step
            # a step that is far too long may overflow: it is then rejected below
            with np.errstate(over="ignore", invalid="ignore"):
                a_ip = half * a
                k1 = half * now.spectrum
                k2 = self.source(a_ip + 0.5 * step * k1).spectrum
                middle = self.source(a_ip + 0.5 * step * k2, want_losses=True)
                k3 = middle.spectrum
                k4 = self.source(half * (a_ip + step * k3)).spectrum
                new = half * (a_ip + step / 6 * (k1 + 2 * k2 + 2 * k3)) + step / 6 * k4
                end = self.source(new, want_losses=True)
                error = step / 10 * float(np.sqrt(np.sum(np.abs(k4 - end.spectrum) ** 2))) / norm
            if not np.isfinite(error):
                error = 1e3 * tol
            factor = min(2.0, max(0.3, 0.9 * (tol / max(error, 1e-300)) ** 0.25))
            if error <= tol:
                for name in self.lost:  # Simpson over the step
                    self.lost[name] += step / 6 * (now.losses[name] + 4 * middle.losses[name]
                                                   + end.losses[name])
                z, a, now = z + step, new, end
                if step == gap:
                    z = targets.pop(0)
                yield z, a, now
            if error > tol or step >= 0.99 * h or factor < 1:
                h = min(self.num.max_step, step * factor)
            if h < 1e-12:
                raise RuntimeError(f"step size collapsed at z = {z * 1e6:.2f} um")
