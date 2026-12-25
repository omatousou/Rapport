"""Signs that a review by eye keeps getting wrong."""

import numpy as np
import pytest

from filament import Material, Numerics, Propagator, Pulse

KERR_ONLY = Material(raman_fraction=0.0)


def on_axis(prop, a):
    return np.abs(prop.to_field(a)[0]) ** 2


def test_self_steepening_builds_the_shock_on_the_trailing_edge():
    """[G00], [R92b], [RG98]: dI/dz + (3 n2 I/c) dI/dt = 0, the crest is delayed."""
    pulse = Pulse(800e-9, 2e-6, 40e-15, 60e-6, 0.0)
    prop = Propagator(pulse, KERR_ONLY, Numerics(n_r=48, radius=250e-6, n_t=1024,
                                                 half_window=120e-15, max_step=1e-4),
                      terms={"kerr", "shock"})
    prop.phase = 0 * prop.phase  # no diffraction, no dispersion
    prop.eta = 0 * prop.eta
    for z, a, _ in prop.steps(5e-3):
        pass
    I, t, dt = on_axis(prop, a), prop.time.t, prop.time.dt
    slope = np.gradient(I, dt)
    assert t[I.argmax()] > 1e-15
    assert -slope.min() > 1.3 * slope.max()
    # method of characteristics: t_crest = 3 n2 I0 z / c
    I0 = on_axis(prop, prop.initial_state()).max()
    assert t[I.argmax()] == pytest.approx(3 * KERR_ONLY.n2 * I0 * z / 2.998e8, rel=0.15)


def test_normal_dispersion_delays_blue():
    pulse = Pulse(800e-9, 1e-12, 30e-15, 60e-6, 0.0)
    prop = Propagator(pulse, KERR_ONLY, Numerics(n_r=48, radius=250e-6, n_t=1024,
                                                 half_window=300e-15), terms={"shock"})
    a = prop.initial_state() * np.exp(1j * prop.phase * 20e-3)
    E = prop.to_field(a)[0]
    t, I = prop.time.t, np.abs(E) ** 2
    freq = -np.gradient(np.unwrap(np.angle(E)), prop.time.dt)  # exp(-i Omega t)
    core = I > 0.2 * I.max()
    assert np.polyfit(t[core], freq[core], 1)[0] > 0


def test_plasma_absorbs_and_never_amplifies():
    """The printed Eq. (4) read with a global i would make this grow."""
    pulse = Pulse(800e-9, 1e-6, 160e-15, 3e-6, 0.0)
    prop = Propagator(pulse, Material(), Numerics(n_r=96, radius=30e-6, n_t=512),
                      terms={"plasma_absorption", "plasma_defocusing", "ionisation_loss",
                             "avalanche"})
    a = prop.initial_state()
    s = prop.source(a, want_losses=True)
    assert s.losses["plasma"] > 0 and s.losses["ionisation"] > 0
    assert 2 * np.vdot(a, s.spectrum).real < 0


def test_kerr_focuses_and_plasma_defocuses():
    pulse = Pulse(800e-9, 0.2e-6, 160e-15, 5e-6, 0.0)
    num = Numerics(n_r=96, radius=40e-6, n_t=256)

    def width(material, terms):
        prop = Propagator(pulse, material, num, terms)
        for _, a, _ in prop.steps(100e-6):
            pass
        flu = (np.abs(prop.to_field(a)) ** 2).sum(axis=1)
        w = prop.radial.weights
        return np.sqrt((w * flu * prop.radial.r**2).sum() / (w * flu).sum())

    linear = width(Material(), set())
    assert width(Material(), {"kerr"}) < linear
    assert width(Material(site_density=2.1e28), {"plasma_defocusing"}) >= linear
