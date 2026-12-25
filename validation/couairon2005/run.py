"""Every simulation behind the comparison with [C05]. About 4 min on 4 cores.

    python run.py <output folder>

The article labels its pulses with P = E/FWHM (Fig. 3: 6.88 MW at 1.1 uJ) while its
Sec. III defines P = E/(tp sqrt(pi/2)); the curves match the first. ``energy`` below
is therefore the labelled energy times tp sqrt(pi/2)/FWHM = 1.0645.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from filament import ALL_TERMS, SILICA_800, Numerics, Pulse, simulate  # noqa: E402

LABEL_TO_ENERGY = 1.0645


def case(energy_uJ, fwhm_fs=160, terms=ALL_TERMS, **material):
    half = 500e-15 if fwhm_fs > 100 else 300e-15
    pulse = Pulse(800e-9, energy_uJ * 1e-6 * LABEL_TO_ENERGY, fwhm_fs * 1e-15, 1e-6, 75e-6)
    return simulate(pulse, replace(SILICA_800, **material), 150e-6,
                    Numerics(half_window=half, tolerance=2e-4), terms, stations=151, t_stride=8)


CASES = {f"160fs_{e}uJ": dict(energy_uJ=e) for e in (1.25, 1.1, 1.0, 0.85, 0.625, 0.45, 0.25)}
CASES |= {f"50fs_{e}uJ": dict(energy_uJ=e, fwhm_fs=50) for e in (4.0, 2.0, 1.0, 0.5, 0.2, 0.1)}
CASES |= {"160fs_1.1uJ_me": dict(energy_uJ=1.1, mass_drude=1.0),
          "160fs_1.1uJ_tau1fs": dict(energy_uJ=1.1, tau_c=1e-15)}


def job(item):
    name, options, folder = item
    result = case(**options)
    result.save(Path(folder) / f"{name}.npz")
    return f"{name}: transmission {result.transmission:.3f}, " \
           f"I max {result.trace['peak_intensity'].max() * 1e-4:.2e} W/cm2"


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[2:] or list(CASES)
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for line in pool.map(job, [(n, CASES[n], out) for n in wanted]):
            print(line, flush=True)
