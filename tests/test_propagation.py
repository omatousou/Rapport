import numpy as np
import pytest

from filament import ALL_TERMS, SILICA_800, Numerics, Propagator, Pulse, simulate

PULSE = Pulse(800e-9, 0.6e-6, 160e-15, 1e-6, 30e-6)
SMALL = dict(n_r=128, radius=25e-6, n_t=512, half_window=400e-15)


def final(tolerance, terms=ALL_TERMS, z=40e-6, **grid):
    prop = Propagator(PULSE, SILICA_800, Numerics(**(SMALL | grid), tolerance=tolerance), terms)
    n = 0
    for _, a, _ in prop.steps(z):
        n += 1
    return prop, a, n


def test_energy_balance_closes_without_shock_terms():
    """Every joule missing from the pulse is in one of the loss channels."""
    prop, a, _ = final(1e-5, ALL_TERMS - {"shock"})
    left = (np.abs(a) ** 2).sum()
    assert sum(prop.lost.values()) > 0.03 * PULSE.energy
    # Raman scattering is the only channel not tallied; it is below 1e-3 here
    assert left + sum(prop.lost.values()) == pytest.approx(PULSE.energy, rel=2e-3)


def test_result_converges_with_the_tolerance():
    _, ref, _ = final(1e-6)
    err = [np.linalg.norm(final(tol)[1] - ref) / np.linalg.norm(ref) for tol in (1e-3, 1e-4)]
    assert err[1] < err[0] and err[1] < 1e-2


def test_recovers_from_a_step_that_is_far_too_long():
    """Trial steps through the focus overflow the avalanche; they must be rejected."""
    prop, a, n = final(3e-3, z=35e-6, first_step=35e-6, max_step=35e-6)
    assert np.isfinite(a).all() and n > 5
    assert (np.abs(a) ** 2).sum() < 1.001 * PULSE.energy


def test_result_file_round_trip(tmp_path):
    r = simulate(PULSE, SILICA_800, 5e-6, Numerics(**SMALL, tolerance=1e-3), stations=3)
    r.save(tmp_path / "r.npz")
    s = type(r).load(tmp_path / "r.npz")
    assert s.params == r.params and np.array_equal(s.fluence, r.fluence)
    assert np.array_equal(s.trace["energy"], r.trace["energy"])
