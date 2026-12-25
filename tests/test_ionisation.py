import numpy as np
import pytest
from scipy.constants import e
from scipy.integrate import solve_ivp

from filament import Material
from filament.carriers import CarrierModel, relax
from filament.keldysh import adiabaticity, keldysh_rate

W0 = 2 * np.pi * 299792458 / 800e-9
W = 1e4       # W/cm^2 -> W/m^2


def test_adiabaticity_is_one_at_the_quoted_intensity():
    assert adiabaticity(3.5e13 * W, W0, 9 * e, 0.64) == pytest.approx(1, abs=5e-3)


def test_multiphoton_limit():
    """[C05]: W -> sigma6 I^6 rho_at with sigma6 = 9.6e-70. beta/2 would give 1.10."""
    I = np.array([1e10, 2e10]) * W
    rate = keldysh_rate(I, W0, 9 * e, 0.64) * 1e-6
    mpi = 9.6e-70 * (I / W) ** 6 * 2.1e22
    assert rate / mpi == pytest.approx([1, 1], abs=0.02)
    assert np.log(rate[1] / rate[0]) / np.log(2) == pytest.approx(6, abs=0.01)


def pulse_intensity(t, peak=4e13 * W):
    return peak * np.exp(-2 * t**2 / 136e-15**2)[None, :]


def reference(m, model, t):
    N0 = m.site_density

    def rhs(s, y):
        I = pulse_intensity(np.array([s]))
        W1, g = float(model.rate(I)[0, 0]), float(model.beta * I[0, 0])
        ne, ns = y
        if not m.ste:
            return [W1 + g * ne - ne / m.tau_trap, 0]
        W2, gs = float(model.rate_ste(I)[0, 0]), float(model.beta_ste * I[0, 0])
        up, back = (W1 + g * ne) * (1 - (ne + ns) / N0), (W2 + gs * ne) * ns / N0
        return [up + back - ne / m.tau_trap, ne / m.tau_trap - back - ns / m.ste_lifetime]

    return solve_ivp(rhs, (t[0], t[-1]), [0, 0], t_eval=t, max_step=0.25e-15,
                     rtol=1e-9, atol=1e10).y


@pytest.mark.parametrize("ste", [False, True])
def test_densities_against_an_adaptive_ode_solver(ste):
    m = Material(ste=ste, depletion=ste, ste_lifetime=1e-12 if ste else np.inf)
    t = np.arange(-300, 300) * 1e-15
    model = CarrierModel(m, W0, 1e-15)
    d = model(pulse_intensity(t))
    ne, ns = reference(m, model, t)
    assert np.abs(np.asarray(d.free[0]) - ne).max() < 5e-3 * ne.max()
    if ste:
        assert np.abs(np.asarray(d.trapped[0]) - ns).max() < 5e-3 * ns.max()


def test_populations_never_exceed_the_number_of_sites():
    m = Material(ste=True, depletion=True, tau_c=1.7e-15)
    t = np.arange(-300, 300) * 1e-15
    d = CarrierModel(m, W0, 1e-15)(pulse_intensity(t, 3e14 * W))
    total = (d.free + d.trapped) / m.site_density
    assert total.max() > 0.5                     # strong excitation really reached
    assert total.max() <= 1 + 1e-12 and d.free.min() >= 0 and d.trapped.min() >= 0


def test_time_marching_is_second_order():
    m = Material(ste=True, depletion=True, tau_c=1.7e-15, ste_lifetime=1e-12)

    def last(dt):
        t = np.arange(-300e-15, 300e-15 + dt / 2, dt)
        return CarrierModel(m, W0, dt)(pulse_intensity(t, 2e13 * W)).free[0, -1]

    ref = last(0.0625e-15)
    e2, e1 = abs(last(2e-15) - ref), abs(last(1e-15) - ref)
    assert np.log2(e2 / e1) == pytest.approx(2, abs=0.35)


def test_relaxation_after_the_pulse():
    m = Material(ste=True, ste_lifetime=1e-12)
    ne, ns = relax(np.array([1.0]), np.array([0.2]), 300e-15, m)
    y = solve_ivp(lambda s, y: [-y[0] / 150, y[0] / 150 - y[1] / 1000], (0, 300), [1.0, 0.2],
                  rtol=1e-10, atol=1e-12).y[:, -1]
    assert [ne[0], ns[0]] == pytest.approx(list(y), rel=1e-7)
