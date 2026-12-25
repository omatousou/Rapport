"""Pump of the Nomarski experiment: 1030 nm, 263 fs, 4 uJ incident, waist at z = 0.

    python run.py <output folder> [case ...]

Cases switch one assumption at a time; ``wrong_sign`` reproduces the frequency axis of
the previous solver (Omega = +2 pi f), everything else equal.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from filament import SILICA_1030, Numerics, Pulse, propagator, simulate  # noqa: E402

FRESNEL = 1 - (0.45 / 2.45) ** 2
WAIST = 11.247e-6                       # sqrt(11.5 x 11.0) um
CASES = {
    "reference": {},
    "wrong_sign": {},
    "avalanche_064": dict(mass_drude=0.64),
    "tau_c_10fs": dict(tau_c=10e-15),
    "trapping_150fs": dict(tau_trap=150e-15),
    "no_ste": dict(ste=False),
}


class WrongSign(propagator.TimeGrid):
    def __init__(self, *args):
        super().__init__(*args)
        self.Omega = -self.Omega


def job(item):
    name, folder = item
    if name == "wrong_sign":
        propagator.TimeGrid = WrongSign
    pulse = Pulse(1030e-9, 4e-6 * FRESNEL, 263e-15, WAIST, 0.0)
    grid = Numerics(n_r=256, radius=60e-6, n_t=1024, half_window=700e-15, tolerance=3e-4)
    result = simulate(pulse, replace(SILICA_1030, **CASES[name]), 350e-6, grid,
                      stations=141, r_keep=30e-6, t_stride=4)
    result.save(Path(folder) / f"{name}.npz")
    return f"{name}: transmission {result.transmission:.3f}, I max " \
           f"{result.trace['peak_intensity'].max() * 1e-4:.2e} W/cm2, rho max " \
           f"{result.trace['peak_free'].max() * 1e-6:.2e} cm-3, {len(result.trace['z'])} steps"


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(os.cpu_count(), max_tasks_per_child=1) as pool:
        for line in pool.map(job, [(n, out) for n in sys.argv[2:] or CASES]):
            print(line, flush=True)
