"""Input pulse: focused Gaussian, [C05] Sec. III."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c

from .material import wavenumber


@dataclass(frozen=True)
class Pulse:
    wavelength: float  # vacuum [m]
    energy: float      # [J]
    fwhm: float        # of the intensity [s]
    waist: float       # 1/e^2 intensity radius at the linear focus [m]
    focus: float       # position of the linear focus, z = 0 being the start [m]

    @property
    def omega0(self):
        return 2 * np.pi * c / self.wavelength

    @property
    def tp(self):
        """1/e half-width of the field, exp(-t^2/tp^2)."""
        return self.fwhm / np.sqrt(2 * np.log(2))

    @property
    def peak_power(self):
        return self.energy / (self.tp * np.sqrt(np.pi / 2))

    @property
    def rayleigh(self):
        return wavenumber(self.omega0) * self.waist**2 / 2

    def radius(self, z=0.0):
        """Linear beam radius at z."""
        return self.waist * np.sqrt(1 + ((z - self.focus) / self.rayleigh) ** 2)

    def envelope(self, r, t):
        """E(r, t) at z = 0 in sqrt(W/m^2), i.e. |E|^2 is the intensity.

        Identical to E0 exp(-r^2/w0^2 - t^2/tp^2 - i k r^2/2f), f = d + zR^2/d.
        """
        q = 1 - 1j * self.focus / self.rayleigh
        e0 = np.sqrt(2 * self.peak_power / np.pi) / self.waist
        space = e0 / q * np.exp(-(r**2) / (self.waist**2 * q))
        return space[:, None] * np.exp(-(t[None, :] ** 2) / self.tp**2)
