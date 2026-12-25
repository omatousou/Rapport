"""Table and figure: this solver against the digitised curves of [C05].

    python compare.py <folder written by run.py>
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "src")]

from filament import SILICA_800, Result  # noqa: E402
from filament.carriers import CarrierModel  # noqa: E402
from style import BLUE, MUTED, ORANGE, plt  # noqa: E402

ART = np.load(HERE / "article_curves.npz")
RUNS = Path(sys.argv[1])
CM2, CM3 = 1e-4, 1e-6
run = lambda name: Result.load(RUNS / f"{name}.npz")


def extent(z, y, level):
    """First and last crossing of a level, linearly interpolated in log y."""
    above = np.flatnonzero(y > level)
    if not len(above):
        return np.nan, np.nan
    i, j = above[0], above[-1]
    cross = lambda a, b: z[a] + (z[b] - z[a]) * np.log(level / y[a]) / np.log(y[b] / y[a])
    return cross(i - 1, i), cross(j, j + 1)


def table():
    rows = ["| E (µJ) | I max article | solver | ρ max article | solver | I(z) rms (dex) |",
            "|---|---|---|---|---|---|"]
    for e in ("0.25", "0.45", "0.625", "0.85", "1.1", "1.25"):
        r = run(f"160fs_{e}uJ")
        z = r.z * 1e6
        I, rho = r.peak_intensity.max(1) * CM2, r.peak_free.max(1) * CM3
        art = np.interp(z, ART[f"intensity_{e}_z"], ART[f"intensity_{e}"])
        rms = np.sqrt(np.mean(np.log10(I / art)[3:-3] ** 2))
        rows.append(f"| {e} | {ART[f'intensity_{e}'].max():.2e} | {I.max():.2e} | "
                    f"{ART[f'density_{e}'].max():.2e} | {rho.max():.2e} | {rms:.3f} |")
    print("\n".join(rows), "\n")

    print("| quantity | article | solver |\n|---|---|---|")
    for e, target in (("0.45", "45 - 90"), ("1.1", "25 - 110")):
        r = run(f"160fs_{e}uJ")
        a, b = extent(r.z * 1e6, r.fluence[:, 0] * CM2, 1.0)
        print(f"| F > 1 J/cm² on axis, {e} µJ (µm) | {target} | {a:.0f} - {b:.0f} |")
    r = run("160fs_1.0uJ")
    a, b = extent(r.z * 1e6, r.peak_free.max(1) * CM3, 1e20)
    width = 2e6 * r.r[(r.peak_free * CM3 > 1e20).any(axis=0)].max()
    print(f"| ρ > 1e20 cm⁻³ at 1 µJ, length x width (µm) | 28 x 4.3 | {b - a:.0f} x {width:.1f} |")
    for e in ("0.1", "0.2", "0.5", "1.0", "2.0", "4.0"):
        article = np.interp(float(e), ART["fig5_energy"], ART["fig5_transmission"])
        print(f"| transmission, 50 fs, {e} µJ (Fig. 5) | {article:.2f} | "
              f"{run(f'50fs_{e}uJ').transmission:.2f} |")
    r = run("160fs_1.1uJ")
    t = r.trace
    e0 = t["energy"][0]
    print(f"| losses at 1.1 µJ: total / ionisation (Fig. 12) | 0.20 / 0.045 | "
          f"{(t['plasma'][-1] + t['ionisation'][-1]) / e0:.2f} / {t['ionisation'][-1] / e0:.3f} |")
    print(f"| transmission at 1 fs collision time | ~0.30 (1 µJ, 50 fs?) | "
          f"{run('160fs_1.1uJ_tau1fs').transmission:.2f} (1.1 µJ, 160 fs) |")
    free, no_avalanche, i = density_at_57()
    print(f"| avalanche gain at z = 57 µm, 1 µJ (Fig. 10) | > 10 | "
          f"{free.max() / no_avalanche.max():.0f} |")


def density_at_57():
    r = run("160fs_1.0uJ")
    i = int(np.argmin(abs(r.z - 57e-6)))
    model = CarrierModel(SILICA_800, 2 * np.pi * 299792458 / 800e-9, r.t[1] - r.t[0],
                         avalanche=False)
    seed = model(r.intensity[i, :1].astype(float)).free[0]
    return r.free[i, 0] * CM3, seed * CM3, i


def figure():
    fig, ax = plt.subplots(2, 3, figsize=(10.6, 6.0), constrained_layout=True)
    for col, e in enumerate(("0.45", "1.1")):
        r = run(f"160fs_{e}uJ")
        z = r.z * 1e6
        for row, (key, name, y) in enumerate((
                ("intensity", "Peak intensity (W/cm²)", r.peak_intensity.max(1) * CM2),
                ("density", "Peak electron density (cm⁻³)", r.peak_free.max(1) * CM3))):
            a = ax[row, col]
            a.semilogy(ART[f"{key}_{e}_z"], ART[f"{key}_{e}"], color=ORANGE, label="article")
            a.semilogy(z, y, color=BLUE, label="this solver")
            a.set(xlim=(0, 150), ylim=((1e12, 1e14), (1e18, 1e21))[row],
                  title=f"{name}, {e} µJ, 160 fs", xlabel="z (µm)")
    ax[0, 0].legend(loc="upper left")

    a = ax[0, 2]
    a.loglog(ART["fig5_energy"], ART["fig5_transmission"], color=ORANGE)
    energies = [0.1, 0.2, 0.5, 1.0, 2.0, 4.0]
    a.loglog(energies, [run(f"50fs_{e}uJ").transmission for e in energies], "o-", color=BLUE,
             ms=7, mec="white", mew=1.2)
    a.set(xlim=(0.03, 6), ylim=(0.35, 1.05), title="Transmission, 50 fs", xlabel="Energy (µJ)")
    a.set_yticks([0.4, 0.5, 0.6, 0.8, 1.0], ["0.4", "0.5", "0.6", "0.8", "1"])
    a.set_xticks([0.1, 1], ["0.1", "1"])
    a.minorticks_off()

    a = ax[1, 2]
    r = run("160fs_1.0uJ")
    free, seed, _ = density_at_57()
    a.semilogy(ART["fig10_t"], ART["fig10_density"], color=ORANGE)
    a.semilogy(r.t * 1e15, np.maximum(free, 1), color=BLUE)
    a.semilogy(r.t * 1e15, np.maximum(seed, 1), color=MUTED, lw=1.3)
    a.annotate("photo-ionisation only", (150, seed[np.searchsorted(r.t, 150e-15)]), (0, -14),
               textcoords="offset points", color=MUTED, fontsize=8.5, ha="center")
    a.set(xlim=(-200, 300), ylim=(1e13, 3e21), title="Electron density at z = 57 µm, 1 µJ (cm⁻³)",
          xlabel="t (fs)")
    fig.savefig(HERE / "comparison.png")


table()
figure()
