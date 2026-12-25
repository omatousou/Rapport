"""Medium: linear dispersion, Kerr/Raman, gap, Drude and trapping constants.

SI units everywhere (W/m^2, m^-3). Reading notes: docs/fiches/.
"""

from dataclasses import dataclass

import numpy as np
from scipy.constants import c, e, epsilon_0, m_e

SELLMEIER_B = np.array([0.6961663, 0.4079426, 0.8974794])
SELLMEIER_L = np.array([0.0684043e-6, 0.1162414e-6, 9.896161e-6])
SELLMEIER_BAND = (0.18e-6, 5.0e-6)  # wavelengths where the fit is defined [m]


def refractive_index(omega):
    """n(omega) of fused silica (Sellmeier)."""
    lam2 = (2 * np.pi * c / np.asarray(omega, float)) ** 2
    n2 = 1 + sum(B * lam2 / (lam2 - L**2) for B, L in zip(SELLMEIER_B, SELLMEIER_L))
    return np.sqrt(n2)


def wavenumber(omega):
    return refractive_index(omega) * omega / c


def group_slowness(omega):
    """k'(omega) = 1/v_g, analytic."""
    lam2 = (2 * np.pi * c / omega) ** 2
    n = refractive_index(omega)
    # d(n^2)/d(omega) = (2/omega) * sum B L^2 lam^2 / (lam^2 - L^2)^2
    dn2 = 2 / omega * sum(B * L**2 * lam2 / (lam2 - L**2) ** 2
                          for B, L in zip(SELLMEIER_B, SELLMEIER_L))
    return n / c + omega / c * dn2 / (2 * n)


@dataclass(frozen=True)
class Material:
    """Defaults = [C05], fused silica at 800 nm."""

    n2: float = 3.54e-20          # Kerr index [m^2/W]
    raman_fraction: float = 0.18  # f_R
    raman_decay: float = 32e-15   # tau_d [s]
    raman_period: float = 12e-15  # tau_s [s]

    gap_eV: float = 9.0           # U_i
    mass_keldysh: float = 0.64    # reduced e-h mass in W_PI [m_e]
    beta_divisor: float = 4.0     # see keldysh_rate; 2 is what [C05] plots in Fig. 2
    # mass in sigma. [C05] never says which; its curves settle it: 0.64, although the
    # quoted rho_c = 1.74e21 cm^-3 needs 1 (validation/couairon2005/README.md)
    mass_drude: float = 0.64
    tau_c: float = 10e-15         # Drude collision time [s]
    tau_trap: float = 150e-15     # tau_r: conduction band -> trapped [s]
    site_density: float = 2.1e28  # rho_at, SiO2 units [m^-3]

    # Extensions of [C05], all off by default
    depletion: bool = False       # rates multiplied by the fraction of intact sites
    ste: bool = False             # follow the trapped excitons [M04]
    ste_gap_eV: float = 6.0       # re-ionisation gap U_s
    ste_lifetime: float = np.inf  # tau_ste, back to the ground state [s]
    ste_line_eV: float = 4.2      # bound resonance seen by the pump [M04]

    @property
    def gap(self):
        return self.gap_eV * e

    @property
    def ste_gap(self):
        return self.ste_gap_eV * e

    def sigma(self, omega0):
        """Inverse-bremsstrahlung cross-section [m^2], [C05] Eq. (5)."""
        n0 = refractive_index(omega0)
        wt = omega0 * self.tau_c
        return (omega0 / c) * e**2 / (n0 * omega0**2 * epsilon_0 * self.mass_drude * m_e) \
            * wt / (1 + wt**2)

    def critical_power(self, omega0):
        """P_cr = lambda^2 / (2 pi n0 n2) [W]."""
        lam = 2 * np.pi * c / omega0
        return lam**2 / (2 * np.pi * refractive_index(omega0) * self.n2)


def critical_density(omega, mass=1.0):
    """rho_c = eps0 m omega^2 / e^2 [m^-3]."""
    return epsilon_0 * mass * m_e * omega**2 / e**2


SILICA_800 = Material()

# Pump of the user's Nomarski experiment. n2 from [Mi98] at 1053 nm.
SILICA_1030 = Material(n2=2.74e-20, mass_drude=1.0, tau_c=1.7e-15, tau_trap=330e-15,
                       depletion=True, ste=True, ste_lifetime=1e-12)
