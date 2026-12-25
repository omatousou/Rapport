"""Time/frequency axis and radial/Hankel axis."""

import numpy as np
from scipy.special import j0, j1, jn_zeros



class TimeGrid:
    """Retarded time t and envelope detuning Omega.

    The carrier is exp(-i omega0 t), so a component of the envelope at detuning
    Omega is exp(-i Omega t). numpy's forward ``fft`` decomposes on
    exp(+i 2 pi f t), hence Omega = -2 pi f. Dropping this minus sign puts the
    shock on the leading edge (tests/test_signs.py).
    """

    def __init__(self, n, half_width):
        self.n = n
        self.dt = 2 * half_width / n
        self.t = (np.arange(n) - n // 2) * self.dt
        self.Omega = -2 * np.pi * np.fft.fftfreq(n, self.dt)


class RadialGrid:
    """Quasi-discrete Hankel transform (Guizar-Sicairos & Gutierrez-Vega 2004).

    r_m = j_m R / S and kappa_n = j_n / R, S = j_{N+1}. In the scaled variable
    f(r_m) sqrt(weights_m) the transform is the symmetric matrix ``H`` with
    H H = 1 (to about 1e-7), so sums over r are exact quadratures, not
    rectangle rules.
    """

    def __init__(self, n, radius):
        zeros = jn_zeros(0, n + 1)
        j, S = zeros[:n], zeros[n]
        amp = np.abs(j1(j))
        self.n, self.radius = n, radius
        self.r = j * radius / S
        self.kappa = j / radius
        self.weights = 4 * np.pi * radius**2 / (S * amp) ** 2  # sum(w f) = int f 2 pi r dr
        self.H = 2 * j0(np.outer(j, j) / S) / (np.outer(amp, amp) * S)

    def transform(self, a):
        """H @ a on complex (n, nt) arrays through one real matrix product."""
        real = a.view(a.real.dtype)
        return (self.H @ real).view(a.dtype)
