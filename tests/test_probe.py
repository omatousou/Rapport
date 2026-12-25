import numpy as np
import pytest

from filament.material import refractive_index
from filament.probe import ProbeModel, abel_matrix


def test_abel_transform_of_a_gaussian():
    r, w = np.linspace(0, 10, 400), 2.0
    f = np.exp(-(r**2) / w**2)
    assert abel_matrix(r) @ f == pytest.approx(np.sqrt(np.pi) * w * f, abs=2e-4)


def test_signs_of_the_three_channels():
    """[Ma97]: Kerr +, free electrons - and absorbing, STE + at 515 nm."""
    p, one, zero = ProbeModel(), np.ones(1), np.zeros(1)
    kerr = p.index_change(zero, zero, 1e17 * one)
    free = p.index_change(1e25 * one, zero, zero)
    ste = p.index_change(zero, 1e25 * one, zero)
    assert kerr.real > 0 and free.real < 0 and ste.real > 0
    assert free.imag > 0 and ste.imag > 0


def test_kerr_channel_is_cross_phase_modulation():
    p = ProbeModel()
    dn = p.index_change(np.zeros(1), np.zeros(1), np.array([1e16]))
    assert dn.real == pytest.approx(2 * p.n2 * 1e16, rel=1e-3)


def test_free_carrier_index_is_drude():
    p = ProbeModel(collision_rate=0.0, valence_density=np.inf)
    from filament.material import critical_density
    dn = p.index_change(np.array([1e24]), np.zeros(1), np.zeros(1))
    expected = -1e24 / (2 * refractive_index(p.omega) * critical_density(p.omega, p.mass))
    assert dn.real == pytest.approx(expected, rel=1e-3)
