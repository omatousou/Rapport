import numpy as np
import pytest

from filament import Material, Numerics, Propagator, Pulse
from filament import material as mat
from filament.grids import RadialGrid


def test_silica_constants_of_C05():
    w0 = 2 * np.pi * 299792458 / 800e-9
    h = w0 * 1e-3
    k2 = (mat.group_slowness(w0 + h) - mat.group_slowness(w0 - h)) / (2 * h)
    assert mat.refractive_index(w0) == pytest.approx(1.453, abs=1e-3)
    assert k2 * 1e30 * 1e-2 == pytest.approx(361, abs=2)            # fs^2/cm
    assert Material().critical_power(w0) == pytest.approx(1.98e6, rel=5e-3)
    assert mat.critical_density(w0) * 1e-6 == pytest.approx(1.74e21, rel=5e-3)


def test_hankel_is_an_orthogonal_involution():
    g = RadialGrid(128, 40e-6)
    assert np.abs(g.H - g.H.T).max() < 1e-12
    assert np.abs(g.H @ g.H - np.eye(128)).max() < 1e-7


def test_radial_quadrature_of_a_gaussian():
    g = RadialGrid(96, 40e-6)
    w = 6e-6
    assert (g.weights * np.exp(-2 * g.r**2 / w**2)).sum() == pytest.approx(np.pi * w**2 / 2, rel=1e-8)


def test_linear_focus_and_energy():
    """75 um before a 1 um waist: the solver must land on the analytic beam."""
    pulse = Pulse(800e-9, 1e-6, 160e-15, 1e-6, 75e-6)
    prop = Propagator(pulse, Material(), Numerics(n_t=128, tolerance=1e-3), terms=set())
    a0 = prop.initial_state()
    assert (np.abs(a0) ** 2).sum() == pytest.approx(1e-6, rel=1e-6)
    a = a0 * np.exp(1j * prop.phase * 75e-6)
    assert (np.abs(a) ** 2).sum() == pytest.approx((np.abs(a0) ** 2).sum(), rel=1e-12)
    I = np.abs(prop.to_field(a)) ** 2
    r = prop.radial.r
    I0 = 2 * pulse.peak_power / (np.pi * pulse.waist**2)
    assert I[0].max() == pytest.approx(I0 * np.exp(-2 * r[0] ** 2 / pulse.waist**2), rel=2e-2)
