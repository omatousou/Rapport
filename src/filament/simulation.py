"""Run one propagation and keep what the figures and the probe need."""

import json
import time as _time
from dataclasses import asdict, dataclass

import numpy as np

from .propagator import ALL_TERMS, Numerics, Propagator


@dataclass
class Result:
    """SI arrays. ``trace`` has one row per accepted step, maps one per station."""

    params: dict
    trace: dict       # z, energy, peak intensity, peak densities, cumulated losses
    z: np.ndarray
    r: np.ndarray
    t: np.ndarray
    fluence: np.ndarray         # (z, r) [J/m^2]
    peak_intensity: np.ndarray  # (z, r) [W/m^2]
    peak_free: np.ndarray       # (z, r) [m^-3]
    intensity: np.ndarray       # (z, r, t)
    free: np.ndarray            # (z, r, t)
    trapped: np.ndarray         # (z, r, t)

    @property
    def transmission(self):
        """Energy left over input energy; light absorbed by the box counts as left."""
        return (self.trace["energy"][-1] + self.trace["box"][-1]) / self.trace["energy"][0]

    def save(self, path):
        arrays = {k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)}
        arrays |= {f"trace_{k}": v for k, v in self.trace.items()}
        np.savez_compressed(path, params=json.dumps(self.params), **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            data = {k: f[k] for k in f.files}
        params = json.loads(str(data.pop("params")))
        trace = {k[6:]: data.pop(k) for k in list(data) if k.startswith("trace_")}
        return cls(params=params, trace=trace, **data)


def simulate(pulse, material, z_end, numerics=Numerics(), terms=ALL_TERMS,
             stations=101, r_keep=15e-6, t_stride=4, progress=None):
    """Propagate from z = 0 to z_end and return a Result."""
    p = Propagator(pulse, material, numerics, terms)
    z = np.linspace(0, z_end, stations)
    n_r = int(np.searchsorted(p.radial.r, r_keep))
    trace = {k: [] for k in ("z", "energy", "peak_intensity", "peak_free", "peak_trapped",
                             "plasma", "ionisation", "box")}
    maps = {k: [] for k in ("fluence", "peak_intensity", "peak_free",
                            "intensity", "free", "trapped")}
    station, start = 0, _time.time()

    for z_now, a, s in p.steps(z_end, stops=z):
        for name, value in p.lost.items():
            trace[name].append(value)
        trace["z"].append(z_now)
        trace["energy"].append(float(np.sum(np.abs(a) ** 2)))
        trace["peak_intensity"].append(float(s.intensity.max()))
        trace["peak_free"].append(float(s.densities.free.max()))
        trace["peak_trapped"].append(float(s.densities.trapped.max()))
        if station < stations and z_now >= z[station] * (1 - 1e-12):
            station += 1
            I, Ne = s.intensity[:n_r], s.densities.free[:n_r]
            Ns = s.densities.trapped[:n_r]
            maps["fluence"].append(I.sum(axis=1) * p.time.dt)
            maps["peak_intensity"].append(I.max(axis=1))
            maps["peak_free"].append(Ne.max(axis=1))
            for name, cube in (("intensity", I), ("free", Ne), ("trapped", Ns)):
                maps[name].append(cube[:, ::t_stride].astype(np.float32))
            if progress:
                progress(f"z = {z_now * 1e6:6.1f} um  {len(trace['z']):5d} steps  "
                         f"I = {trace['peak_intensity'][-1] * 1e-4:.2e} W/cm2  "
                         f"rho = {trace['peak_free'][-1] * 1e-6:.2e} cm-3  "
                         f"{_time.time() - start:.0f} s")

    params = {"pulse": asdict(pulse), "material": asdict(material),
              "numerics": asdict(numerics), "terms": sorted(terms), "z_end": z_end}
    return Result(params=params, trace={k: np.array(v) for k, v in trace.items()},
                  z=z, r=p.radial.r[:n_r], t=p.time.t[::t_stride],
                  **{k: np.array(v) for k, v in maps.items()})
