"""What a transverse probe sees: complex index, phase, transmission.

Index model: Martin et al. 1997, Eq. (2). Geometry: probe along y, pump along z,
rotational symmetry around z.
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c, e, epsilon_0, hbar, m_e

from .carriers import relax
from .material import group_slowness, refractive_index


@dataclass(frozen=True)
class ProbeModel:
    """Defaults: [Ma97] Table II, SiO2."""

    wavelength: float = 515e-9
    fwhm: float = 0.0              # probe duration [s], 0 = instantaneous
    n2: float = 3.0e-20            # [Mi98] at 527 nm; the probe sees 2 n2 I (XPM)
    mass: float = 0.5              # conduction band [m_e]
    collision_rate: float = 1.5e15  # 1/tau_e-ph [1/s]
    ste_lines: tuple = ((5.2, 0.4, 1.5), (4.2, 0.15, 1.0))  # (energy, f, width) in eV, 1, eV
    # Oscillators behind n0^2 - 1: valence ELECTRONS (8 per SiO2), not SiO2 units.
    # Counting units would make the trapped-exciton plateau negative at 515 nm.
    valence_density: float = 8 * 2.1e28

    @property
    def omega(self):
        return 2 * np.pi * c / self.wavelength

    def ste_response(self):
        """sum_j f_j / (w_j^2 - w^2 - i w g_j) [s^2], positive real part below the lines."""
        w, ev = self.omega, e / hbar
        return sum(f / ((E * ev) ** 2 - w**2 - 1j * w * g * ev) for E, f, g in self.ste_lines)

    def index_change(self, free, trapped, intensity):
        """Complex n - n0; Im > 0 absorbs."""
        w, n0 = self.omega, refractive_index(self.omega)
        plasma = e**2 / (epsilon_0 * m_e)
        eps = (n0**2 * np.ones_like(free)
               - (n0**2 - 1) * (free + trapped) / self.valence_density
               - plasma / self.mass * free / (w**2 + 1j * w * self.collision_rate)
               + plasma * trapped * self.ste_response()
               + 4 * n0 * self.n2 * intensity)
        return np.sqrt(eps) - n0


def abel_matrix(r):
    """A with (A f)(x_i) = 2 int_{x_i}^{R} f(r) r dr / sqrt(r^2 - x_i^2), x = r.

    f is linear between nodes and zero after the last one.
    """
    r = np.asarray(r, float)
    n = len(r)
    A = np.zeros((n, n))
    for i in range(n):
        lo, hi = r[i:-1], r[i + 1:]
        s_lo, s_hi = np.sqrt(lo**2 - r[i] ** 2), np.sqrt(hi**2 - r[i] ** 2)
        # int r/sqrt = s,  int r^2/sqrt = (r s + x^2 ln(r + s))/2
        J0 = s_hi - s_lo
        log = np.log((hi + s_hi) / np.maximum(lo + s_lo, 1e-30)) if r[i] > 0 else 0.0
        J1 = 0.5 * (hi * s_hi - lo * s_lo + r[i] ** 2 * log)
        step = hi - lo
        A[i, i:-1] += 2 * (hi * J0 - J1) / step
        A[i, i + 1:] += 2 * (J1 - lo * J0) / step
    return A


class TransverseProbe:
    """Phase and transmission maps (z, x) of a ``Result``."""

    def __init__(self, result, model=ProbeModel(), material=None, x=None, na=None):
        self.res, self.model, self.material, self.na = result, model, material, na
        self.k0 = 2 * np.pi / model.wavelength
        r = result.r
        self.x = np.linspace(-r[-1], r[-1], 401) if x is None else np.asarray(x)
        self.project = abel_matrix(r)
        # pump front crosses the plane z at t = z/v_g
        self.arrival = result.z * group_slowness(2 * np.pi * c / result.params["pulse"]["wavelength"])

    def densities(self, i_z, t):
        """(free, trapped, intensity) at plane i_z and retarded time t (interpolated)."""
        res, tt = self.res, self.res.t
        if t <= tt[0]:
            zero = np.zeros(len(res.r))
            return zero, zero, zero
        if t >= tt[-1]:
            free, trapped = relax(res.free[i_z, :, -1].astype(float),
                                  res.trapped[i_z, :, -1].astype(float), t - tt[-1], self.material)
            return free, trapped, np.zeros_like(free)
        j = np.searchsorted(tt, t) - 1
        w = (t - tt[j]) / (tt[j + 1] - tt[j])
        return tuple(((1 - w) * cube[i_z, :, j] + w * cube[i_z, :, j + 1]).astype(float)
                     for cube in (res.free, res.trapped, res.intensity))

    def field(self, delay, co_moving=False):
        """Complex transmitted probe field (z, x), 1 without pump.

        delay: probe time minus pump arrival at z = 0. co_moving=True takes the
        same retarded time in every plane (curve against the local delay).
        """
        if self.model.fwhm:
            nodes, weights = np.polynomial.hermite.hermgauss(7)
            tp = self.model.fwhm / np.sqrt(2 * np.log(2))
            times = delay + nodes * tp / np.sqrt(2)
            weights = weights / weights.sum()
        else:
            times, weights = [delay], [1.0]
        total = 0
        for t, w in zip(times, weights):
            chord = np.empty((len(self.res.z), len(self.res.r)), complex)
            for i in range(len(self.res.z)):
                local = t if co_moving else t - self.arrival[i]
                chord[i] = self.project @ self.model.index_change(*self.densities(i, local))
            total = total + w * np.exp(1j * self.k0 * chord)
        real = np.array([np.interp(np.abs(self.x), self.res.r, row.real, right=1.0) for row in total])
        imag = np.array([np.interp(np.abs(self.x), self.res.r, row.imag, right=0.0) for row in total])
        return self._aperture(real + 1j * imag)

    def _aperture(self, field):
        """Low-pass by the numerical aperture of the imaging lens."""
        if not self.na:
            return field
        cut = self.na / self.model.wavelength
        fz = np.fft.fftfreq(field.shape[0], self.res.z[1] - self.res.z[0])[:, None]
        fx = np.fft.fftfreq(field.shape[1], self.x[1] - self.x[0])[None, :]
        inside = fz**2 + fx**2 <= cut**2
        return 1 + np.fft.ifft2(np.fft.fft2(field - 1) * inside)
