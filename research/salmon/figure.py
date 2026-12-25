"""Excited density after one pulse: ab initio Bloch equations, TDDFT check, Keldysh formula.

    python figure.py --quartz runs/gs [--centred centred/gs --glass g0/gs g1/gs] [--tddft runs/E1.50_800nm]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.constants import c, e, epsilon_0

import bloch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "validation")]
from filament.keldysh import keldysh_rate, refractive_index  # noqa: E402
from style import AQUA, BLUE, INK, MUTED, ORANGE, plt  # noqa: E402

LENGTH, DT = 8.0, 0.08                                   # fs, a.u.
FIELDS = np.array([0.5, 0.75, 1.0, 1.5, 2.0])            # V/angstrom, inside the solid


def ab_initio(gs, wavelength, fields=FIELDS, length=LENGTH):
    return np.array([bloch.density(bloch.propagate(gs, bloch.pulse(f, wavelength, length, DT)[1], DT)[0], gs) for f in fields])


def keldysh(wavelength, gap, mass, fields, length=LENGTH):
    """Integral of the Keldysh rate over the same envelope (cm^-3)."""
    omega = 2 * np.pi * c / (wavelength * 1e-9)
    t = np.linspace(0, length * 1e-15, 1000)
    envelope = np.sin(np.pi * t / t[-1]) ** 2
    intensity = lambda f: 0.5 * refractive_index(omega) * c * epsilon_0 * (f * 1e10 * envelope) ** 2
    return np.array([1e-6 * np.trapezoid(keldysh_rate(np.maximum(intensity(f), 1e12), omega, gap * e, mass), t) for f in fields])


def band_edge_mass(gs):
    """k.p mass of the lowest conduction band along z; needs a mesh containing Gamma."""
    k = np.argmin(gs.energy[:, gs.occupied])
    n = gs.occupied
    gaps = gs.energy[k, n] - np.delete(gs.energy[k], n)
    return 1 / (1 + 2 * np.sum(np.abs(np.delete(gs.momentum[k, n], n)) ** 2 / gaps))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quartz", required=True)
    p.add_argument("--centred")
    p.add_argument("--glass", nargs="*", default=[])
    p.add_argument("--tddft", nargs="*", default=[])
    p.add_argument("--name", default="sio2")
    a = p.parse_args()

    gs = bloch.load(a.quartz, a.name)
    print(f"quartz: {len(gs.energy)} k points, {gs.energy.shape[1]} bands, smallest direct gap {gs.gap:.2f} eV")
    fig, axes = plt.subplots(1, 2 if a.glass else 1, figsize=(10 if a.glass else 5.2, 3.9), squeeze=False, sharey=True)
    ax = axes[0, 0]
    fine = np.geomspace(0.45, 2.2, 40)
    for wavelength, colour in ((400, BLUE), (800, ORANGE)):
        n = ab_initio(gs, wavelength)
        ax.loglog(FIELDS, n, "o", ms=7, color=colour, label=f"ab initio, {wavelength} nm")
        for mass, style in ((0.3, "-"), (0.64, ":")):
            ax.loglog(fine, keldysh(wavelength, gs.gap, mass, fine), style, lw=1.5, color=colour)
            ratio = keldysh(wavelength, gs.gap, mass, FIELDS) / n
            print(f"{wavelength} nm  Keldysh/ab initio, m = {mass}:", " ".join(f"{x:.2f}" for x in ratio))
        print(f"{wavelength} nm  ab initio (cm^-3):", " ".join(f"{x:.2e}" for x in n))
    ax.plot([], [], "-", color=MUTED, lw=1.5, label="Keldysh, m = 0.30")
    ax.plot([], [], ":", color=MUTED, lw=1.5, label="Keldysh, m = 0.64")
    ax.set(xlabel="peak field in the solid (V/Å)", ylabel="excited density (cm$^{-3}$)", title=f"α-quartz, {LENGTH:.0f} fs cos² pulse")
    ax.legend()
    for axis in axes[0]:
        axis.set_xticks(FIELDS, [str(f) for f in FIELDS]); axis.minorticks_off()

    if a.glass:
        ax = axes[0, 1]
        ref = bloch.load(a.centred)
        print(f"quartz, mesh with Gamma: gap {ref.gap:.2f} eV, conduction mass along z {band_edge_mass(ref):.2f}")
        crystal = ab_initio(ref, 800)
        samples = []
        for g in a.glass:
            s = bloch.load(g)
            samples.append(ab_initio(s, 800))
            print(f"{g}: gap {s.gap:.2f} eV, density", " ".join(f"{x:.2e}" for x in samples[-1]),
                  " ratio to quartz", " ".join(f"{x:.2f}" for x in samples[-1] / crystal))
        ax.loglog(FIELDS, crystal, "o-", ms=6, color=ORANGE, label="α-quartz")
        for k, s in enumerate(samples):
            ax.loglog(FIELDS, s, "s-", ms=5, lw=1.2, color=AQUA, label="glass, one line per sample" if k == 0 else None)
        ax.set(xlabel="peak field in the solid (V/Å)", title="Crystal and glass, 800 nm"); ax.legend()

    for folder in a.tddft:                               # last line of nex.data: time, electrons per cell
        folder = Path(folder)
        last = np.loadtxt(next(folder.glob("*_nex.data")))[-1]
        text = (folder / "in").read_text().replace("d0", "")
        value = lambda key: float(text.split(key + " =")[1].split()[0])
        f, wavelength, length = value("E_amplitude1"), 1239.84198 / value("omega1"), value("tw1")
        same = ab_initio(gs, wavelength, [f], length)[0]
        print(f"TDDFT {f} V/A {wavelength:.0f} nm {length} fs: {bloch.density(last[1], gs):.2e} cm^-3 at {last[0]:.2f} fs, "
              f"Bloch on the same pulse {same:.2e}")
    fig.savefig(Path(__file__).with_name("excitation.png"))


if __name__ == "__main__":
    main()
