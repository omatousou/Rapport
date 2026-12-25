"""Excited density after one pulse: ab initio Bloch equations, TDDFT check, Keldysh formula.

    python figure.py --quartz runs/gs [--centred centred/gs] [--glass g0/gs g1/gs] [--tddft runs/E1.50_800nm]

--quartz and --tddft must share the same k mesh for the ratio printed at the end to mean anything.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.constants import c, e, epsilon_0

import bloch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "validation")]
from filament.keldysh import keldysh_rate, refractive_index  # noqa: E402
from style import AQUA, BLUE, MUTED, ORANGE, plt  # noqa: E402

LENGTH, DT = 8.0, 0.08                                   # fs, a.u.
FIELDS = np.array([0.5, 0.75, 1.0, 1.5, 2.0])            # V/angstrom, inside the solid


def ab_initio(gs, wavelength, fields=FIELDS, length=LENGTH):
    run = lambda f: bloch.propagate(gs, bloch.pulse(f, wavelength, length, DT)[1], DT)[0]
    with ThreadPoolExecutor(os.cpu_count()) as pool:     # set OPENBLAS_NUM_THREADS=1
        return bloch.density(np.array(list(pool.map(run, fields))), gs)


def keldysh(wavelength, gap, mass, fields, length=LENGTH):
    """Integral of the Keldysh rate over the same envelope (cm^-3)."""
    omega = 2 * np.pi * c / (wavelength * 1e-9)
    t = np.linspace(0, length * 1e-15, 1000)
    envelope = np.sin(np.pi * t / t[-1]) ** 2
    intensity = lambda f: 0.5 * refractive_index(omega) * c * epsilon_0 * (f * 1e10 * envelope) ** 2
    return np.array([1e-6 * np.trapezoid(keldysh_rate(np.maximum(intensity(f), 1e12), omega, gap * e, mass), t) for f in fields])


def fit(yields):
    """Gap (eV) and reduced mass of the Keldysh formula closest to {wavelength: density}, and its rms error (dex)."""
    grid = [(u, m) for u in np.arange(5.6, 8.6, 0.1) for m in np.arange(0.15, 1.01, 0.05)]
    error = [np.sqrt(np.mean([np.log10(keldysh(w, u, m, FIELDS) / n) ** 2 for w, n in yields.items()])) for u, m in grid]
    return (*grid[int(np.argmin(error))], min(error))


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
    print(f"quartz: {len(gs.energy)} k points, {gs.energy.shape[1]} bands")
    edge = None
    if a.centred:
        ref = bloch.load(a.centred)
        edge = ref.gap, band_edge_mass(ref)
        print(f"band edge (mesh with Gamma): direct gap {edge[0]:.2f} eV, conduction mass along z {edge[1]:.2f}")
    yields = {w: ab_initio(gs, w) for w in (400, 800)}
    gap, mass, rms = fit(yields)
    print(f"best Keldysh: U = {gap:.1f} eV, m = {mass:.2f}, rms {rms:.2f} dex")

    fig, axes = plt.subplots(1, 2 if a.glass else 1, figsize=(10 if a.glass else 5.2, 3.9), squeeze=False, constrained_layout=True)
    ax = axes[0, 0]
    fine = np.geomspace(0.45, 2.2, 40)
    curves = {f"Keldysh, U = {gap:.1f} eV, m = {mass:.2f} (fit)": (gap, mass, "-")}
    if edge:
        curves[f"Keldysh, U = {edge[0]:.1f} eV, m = {edge[1]:.2f} (band edge)"] = (*edge, ":")
    for (wavelength, n), colour in zip(yields.items(), (BLUE, ORANGE)):
        ax.loglog(FIELDS, n, "o", ms=7, color=colour, label=f"ab initio, {wavelength} nm")
        print(f"{wavelength} nm  ab initio (cm^-3):", " ".join(f"{x:.2e}" for x in n))
        for label, (u, m, style) in curves.items():
            ax.loglog(fine, keldysh(wavelength, u, m, fine), style, lw=1.5, color=colour)
            print(f"{wavelength} nm  {label} / ab initio:", " ".join(f"{x:.2f}" for x in keldysh(wavelength, u, m, FIELDS) / n))
    for label, (_, _, style) in curves.items():
        ax.plot([], [], style, color=MUTED, lw=1.5, label=label)
    ax.set(xlabel="peak field in the solid (V/Å)", ylabel="excited density (cm$^{-3}$)", title=f"α-quartz, {LENGTH:.0f} fs cos² pulse")
    ax.legend(fontsize=7.5)

    if a.glass:
        ax = axes[0, 1]

        def ratio(folder):
            """Yield over that of quartz with the same energy cutoff: missing bands would fake a ratio."""
            other = bloch.load(folder)
            r = ab_initio(other, 800) / ab_initio(gs.below(other.cutoff), 800)
            print(f"{folder}: gap {other.gap:.2f} eV, cutoff {other.cutoff:.0f} eV, over quartz", " ".join(f"{x:.2f}" for x in r))
            return r

        for k, g in enumerate(a.glass):
            ax.semilogx(FIELDS, ratio(g), "s-", ms=5, lw=1.2, color=AQUA, label="glass, one line per sample" if k == 0 else None)
        if a.centred:
            ax.semilogx(FIELDS, ratio(a.centred), "o--", ms=5, lw=1.2, color=MUTED, label="quartz, other k mesh")
        ax.axhline(1, color=ORANGE, lw=1.5)
        ax.set(xlabel="peak field in the solid (V/Å)", ylabel="excited density / α-quartz", title="Glass over crystal, 800 nm", ylim=0)
        ax.legend()

    for axis in axes[0]:
        axis.set_xticks(FIELDS, [str(f) for f in FIELDS])
        axis.tick_params(which="minor", bottom=False, labelbottom=False)
    fig.savefig(Path(__file__).with_name("excitation.png"))

    for folder in a.tddft:                               # give --quartz the k mesh of the TDDFT run
        folder = Path(folder)
        # columns: time, electrons in the computed conduction bands, holes. The holes count everything.
        time, _, holes = np.loadtxt(next(folder.glob("*_nex.data")))[-1]
        text = (folder / "in").read_text().replace("d0", "")
        value = lambda key: float(text.split(key + " =")[1].split()[0])
        field, wavelength, length = value("E_amplitude1"), 1239.84198 / value("omega1"), value("tw1")
        frozen = ab_initio(gs, wavelength, [field], length)[0]
        print(f"TDDFT {field} V/A, {wavelength:.0f} nm, {length:.0f} fs: {bloch.density(holes, gs):.2e} cm^-3 at {time:.1f} fs, "
              f"frozen potential {frozen:.2e}, ratio {bloch.density(holes, gs) / frozen:.2f}")


if __name__ == "__main__":
    main()
