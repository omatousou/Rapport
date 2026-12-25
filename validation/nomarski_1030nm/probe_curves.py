"""What the 515 nm Nomarski probe sees of the runs of ``run.py``.

    python probe_curves.py <folder written by run.py>

Phase and transmission at z = 150 um, x = 0 against the delay (0 = pump at that plane),
with the 263 fs probe and the NA = 0.23 objective; maps at +150 fs and +1.5 ps.
"""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1] / "src")]

from filament import SILICA_1030, Result  # noqa: E402
from filament.probe import ProbeModel, TransverseProbe  # noqa: E402
from run import CASES  # noqa: E402
from style import AQUA, BLUE, MUTED, ORANGE, plt  # noqa: E402

RUNS = Path(sys.argv[1])
Z_READ, PROBE_FWHM, NA = 150e-6, 263e-15, 0.23
OLD = HERE.parents[1] / "archive/solver_1630/notebooks/runs_z0/curve_4uJ.csv"
NM_PER_RAD = 515 / (2 * np.pi)
delays = np.arange(-600, 2001, 50) * 1e-15


def probe(name, model=ProbeModel(fwhm=PROBE_FWHM)):
    r = Result.load(RUNS / f"{name}.npz")
    return TransverseProbe(r, model, replace(SILICA_1030, **CASES[name]), na=NA)


def curve(p):
    """(phase, transmission) on axis at Z_READ for every delay."""
    iz, ix = int(np.argmin(abs(p.res.z - Z_READ))), len(p.x) // 2
    e = np.array([p.field(d + p.arrival[iz])[iz, ix] for d in delays])
    return np.angle(e), abs(e) ** 2


def features(phase):
    peak = int(np.argmax(np.where(delays < 0.4e-12, phase, -9)))
    trough = peak + int(np.argmin(phase[peak:]))
    return dict(peak_nm=phase[peak] * NM_PER_RAD, trough_nm=phase[trough] * NM_PER_RAD,
                plateau_nm=phase[-1] * NM_PER_RAD, peak_to_trough_fs=(delays[trough] - delays[peak]) * 1e15)


if __name__ == "__main__":
    names = [n for n in CASES if (RUNS / f"{n}.npz").exists()]
    curves = {n: curve(probe(n)) for n in names}
    print("| case | OPL peak / trough / +2 ps (nm) | peak to trough (fs) | T min | pump T |")
    print("|---|---|---|---|---|")
    for n in names:
        f = features(curves[n][0])
        print(f"| {n} | {f['peak_nm']:.1f} / {f['trough_nm']:.1f} / {f['plateau_nm']:.1f} | "
              f"{f['peak_to_trough_fs']:.0f} | {curves[n][1].min():.3f} | "
              f"{Result.load(RUNS / f'{n}.npz').transmission:.3f} |")

    fig, ax = plt.subplots(2, 2, figsize=(10, 6.2), constrained_layout=True)
    old = np.genfromtxt(OLD, delimiter=",", names=True)
    a = ax[0, 0]
    a.plot(old["delay_fs"] * 1e-3 - 0.732, old["opl_nm"], color=MUTED, lw=1.2, label="previous solver")
    a.plot(delays * 1e12, curves["reference"][0] * NM_PER_RAD, color=BLUE, label="this solver")
    a.set(xlim=(-0.6, 2), title="Optical path at z = 150 µm (nm)", xlabel="delay (ps)")
    a.legend()
    a = ax[0, 1]
    for n, color, label in (("reference", BLUE, "reference"), ("trapping_150fs", ORANGE, "τr = 150 fs"),
                            ("tau_c_10fs", AQUA, "τc = 10 fs")):
        if n in curves:
            a.plot(delays * 1e12, curves[n][0] * NM_PER_RAD, color=color, label=label)
    a.set(xlim=(-0.6, 2), title="Sensitivity of the optical path (nm)", xlabel="delay (ps)")
    a.legend()
    p = probe("reference")
    iz = int(np.argmin(abs(p.res.z - Z_READ)))
    maps = [np.angle(p.field(d + p.arrival[iz])) * NM_PER_RAD for d in (0.15e-12, 1.5e-12)]
    vmax = max(abs(m).max() for m in maps)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", "#ec4647"])
    for a, m, d in zip(ax[1], maps, ("+0.15 ps", "+1.5 ps")):
        im = a.pcolormesh(p.res.z * 1e6, p.x * 1e6, m.T, cmap=cmap, vmin=-vmax, vmax=vmax, rasterized=True)
        a.set(title=f"Optical path map, delay {d}", xlabel="z (µm)", ylabel="x (µm)", ylim=(-20, 20))
        a.grid(False)
    fig.colorbar(im, ax=ax[1], label="nm", shrink=0.9)
    fig.savefig(HERE / "probe.png")
