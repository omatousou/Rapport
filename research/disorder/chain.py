"""What does disorder change? A driven two-band chain, ordered and disordered.

    H = sum_i (-1)^i D |i><i| - sum_i t_i (e^{-i phi(t)} |i><i+1| + h.c.),   phi = e A(t) d / hbar

Toy model: it separates the two effects of amorphisation (smaller gaps somewhere, no
long-range phase coherence) but its numbers are not those of SiO2.
Bond disorder: t_i = t (1 + s g_i). Site disorder: energies D(-1)^i + w g_i. g_i ~ N(0, 1).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "validation"))
from style import AQUA, BLUE, INK, MUTED, ORANGE, plt  # noqa: E402

GAP, HOP, SPACING = 9.0, 2.0, 2.6                       # eV, eV, angstrom
HBAR = 0.6582120                                        # eV fs
SITES = 120


def drive(field, wavelength, length, dt):
    """Peierls phase e A d / hbar of a cos^2 pulse; field in V/angstrom."""
    omega = 2 * np.pi * 299.792458 / wavelength
    t = np.arange(0, length + dt, dt)
    return t, omega, -field * SPACING / (HBAR * omega) * np.sin(np.pi * t / length) ** 2 * np.cos(omega * (t - length / 2))


def run(phase, dt, bond, site, rng):
    """Half-filled periodic chain. Returns the excited fraction and the current j(t) per site."""
    sign = (-1.0) ** np.arange(SITES)
    onsite = sign * GAP / 2 + site * rng.standard_normal(SITES)
    hop = HOP * (1 + bond * rng.standard_normal(SITES))
    h = np.diag(onsite) - np.diag(hop[:-1], 1) - np.diag(hop[:-1], -1)
    h[0, -1] = h[-1, 0] = -hop[-1]
    energy, states = np.linalg.eigh(h)
    c = states[:, : SITES // 2].astype(complex)
    even, odd = np.arange(0, SITES, 2), np.arange(1, SITES, 2)
    half = np.exp(-0.5j * dt / HBAR * onsite)[:, None]

    def bonds(left, tau, ph):
        """Exact exponential of the independent bonds (left, left + 1)."""
        right = (left + 1) % SITES
        a, b = np.cos(hop[left] * tau / HBAR)[:, None], 1j * np.sin(hop[left] * tau / HBAR)[:, None]
        x, y = c[left], c[right]
        c[left], c[right] = a * x + b * np.exp(-1j * ph) * y, a * y + b * np.exp(1j * ph) * x

    current = np.empty(len(phase) - 1)
    for k in range(len(phase) - 1):
        ph = 0.5 * (phase[k] + phase[k + 1])
        c *= half
        bonds(even, dt / 2, ph)
        bonds(odd, dt, ph)
        bonds(even, dt / 2, ph)
        c *= half
        link = np.sum(c.conj() * np.roll(c, -1, axis=0), axis=1)
        current[k] = 2 * np.sum(hop * np.imag(np.exp(-1j * phase[k + 1]) * link)) / SITES
    empty = states[:, SITES // 2:].conj().T @ c
    return np.sum(np.abs(empty) ** 2) / (SITES // 2), current, energy[SITES // 2] - energy[SITES // 2 - 1]


def spectrum(current, dt, omega):
    window = np.hanning(len(current))
    s = np.abs(np.fft.rfft(window * np.gradient(current, dt), 8 * len(current))) ** 2
    order = 2 * np.pi * np.fft.rfftfreq(8 * len(current), dt) / omega
    return order, s


def main():
    dt, length, wavelength = 0.02, 30.0, 1700.0
    cases = {"ordered": (0.0, 0.0), "weak disorder": (0.05, 0.25), "strong disorder": (0.10, 0.80)}
    colours = dict(zip(cases, (BLUE, AQUA, ORANGE)))
    samples = 6
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7))
    fields = np.array([0.5, 0.7, 1.0, 1.4])
    for name, (bond, site) in cases.items():
        n = 1 if name == "ordered" else samples
        excited = []
        for f in fields:
            t, omega, ph = drive(f, wavelength, length, dt)
            out = [run(ph, dt, bond, site, np.random.default_rng(s)) for s in range(n)]
            excited.append(np.mean([o[0] for o in out]))
            if f == 1.0:                                # the detector sees the sum of the fields: average j, not |j|^2
                order, s = spectrum(np.mean([o[1] for o in out], axis=0), dt, omega)
                print(f"{name:16s} gap {np.mean([o[2] for o in out]):.2f} eV  harmonics 3-21:",
                      " ".join(f"{np.log10(s[np.abs(order - q) < 0.5].max()):.1f}" for q in range(3, 23, 2)))
        print(f"{name:16s} excited fraction", " ".join(f"{x:.2e}" for x in excited))
        left.loglog(fields, excited, "o-", color=colours[name], ms=5, label=name)
        keep = order < 26
        right.semilogy(order[keep], s[keep], color=colours[name], lw=1.3, label=name)
    left.set(xlabel="peak field (V/Å)", ylabel="excited fraction", title="Excitation after the pulse")
    left.set_xticks(fields, [str(f) for f in fields]); left.minorticks_off()
    right.set(xlabel="harmonic order (1700 nm)", ylabel="intensity (arb. unit)", title="Harmonics at 1 V/Å", xticks=range(1, 26, 4))
    right.set_ylim(1e-4, None)
    left.legend()                                      # same colours in both panels
    fig.savefig(Path(__file__).with_name("chain.png"))


if __name__ == "__main__":
    main()
