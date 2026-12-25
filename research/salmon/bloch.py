"""Ab initio Bloch equations on the SALMON ground state (velocity gauge, frozen potential).

    i d|c> = [eps_n(k) + A(t) p_mn(k)] |c>          atomic units, field along z

eps and p = <m|p - i[r, V_nl]|n> are read from sio2_eigen.data and sio2_tm.data.
One pulse takes seconds. The velocity gauge converges slowly with the bands: at 1.5 V/angstrom,
quartz needs ~200 of them (70 eV above the valence band), 64 lose a third of the yield.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HARTREE, FS, ANGSTROM = 27.211386, 41.341374, 1.8897261      # eV, a.u. of time per fs, bohr per angstrom
VOLT_PER_ANGSTROM = 1 / 51.422067                            # field, a.u.


@dataclass
class GroundState:
    energy: np.ndarray                                       # (k, band), hartree
    momentum: np.ndarray                                     # (k, band, band), along z
    weight: np.ndarray                                       # (k,), sums to 1; not uniform on a centred mesh
    occupied: int
    volume: float                                            # bohr^3

    @property
    def gap(self):
        """Smallest direct gap of the k mesh (eV)."""
        return HARTREE * (self.energy[:, self.occupied] - self.energy[:, self.occupied - 1]).min()

    def below(self, energy):
        """Keep the bands that start less than ``energy`` (eV) above the valence band maximum."""
        top = self.energy[:, self.occupied - 1].max()
        return self.truncated(int(np.sum(HARTREE * (self.energy.min(axis=0) - top) < energy)))

    @property
    def cutoff(self):
        """Energy of the last band above the valence band maximum (eV)."""
        return HARTREE * (self.energy[:, -1].min() - self.energy[:, self.occupied - 1].max())

    def truncated(self, bands):
        return GroundState(self.energy[:, :bands], self.momentum[:, :bands, :bands], self.weight,
                           self.occupied, self.volume)


def load(folder, name="sio2"):
    """Read a SALMON ground state (theory = 'dft', yn_out_tm = 'y', unit_system = 'A_eV_fs')."""
    folder = Path(folder)
    info = (folder / f"{name}_info.data").read_text()
    occupied = int(re.search(r"Number of electrons =\s*(\d+)", info)[1]) // 2
    box = np.array(re.search(r"Size of the box \(A\) =(.*)", info)[1].split(), float)
    volume = (np.prod(box) if len(box) == 3 else abs(np.linalg.det(box.reshape(3, 3)))) * ANGSTROM**3
    cache = folder / "ground_state.npz"
    if not cache.exists():
        rows = [l.split() for l in open(folder / f"{name}_eigen.data") if not l.lstrip().startswith(("#", "k"))]
        bands = max(int(r[0]) for r in rows)
        energy = np.array([float(r[1]) for r in rows]).reshape(-1, bands) / HARTREE
        z = np.loadtxt(folder / f"{name}_tm.data", comments="#", usecols=(7, 8)).reshape(2, len(energy), bands, bands, 2)
        p = z.sum(axis=0) @ [1, 1j]
        np.savez(cache, energy=energy, momentum=(p + p.conj().swapaxes(1, 2)) / 2)
    d = np.load(cache)
    lines = [l.split() for l in open(folder / f"{name}_k.data") if not l.lstrip().startswith("#")]
    weight = np.array([float(l[4]) for l in lines if len(l) == 5])       # the other lines are lattice vectors
    assert len(weight) == len(d["energy"])
    return GroundState(d["energy"], d["momentum"], weight / weight.sum(), occupied, volume)


def pulse(field, wavelength, length, dt=0.04):
    """SALMON's 'Acos2' with zero phase: A ~ cos^2 sin, so |E| peaks at the centre of the pulse.

    field in V/angstrom, wavelength in nm, full length in fs. Returns t, A (a.u.).
    """
    omega = 45.563353 / wavelength
    duration = length * FS
    t = np.arange(0, duration + 2 * dt, dt)
    envelope = np.where(t < duration, np.sin(np.pi * np.minimum(t, duration) / duration) ** 2, 0)
    return t, -field * VOLT_PER_ANGSTROM / omega * envelope * np.sin(omega * (t - duration / 2))


def propagate(gs, a, dt, observe=0):
    """Strang splitting exp(-i eps dt/2) exp(-i A p dt) exp(-i eps dt/2). Returns n(t) per cell and j(t)."""
    n, nb, occ = len(gs.energy), gs.energy.shape[1], gs.occupied
    p, u = np.linalg.eigh(gs.momentum)                       # p is constant: one diagonalisation per k
    half = np.exp(-0.5j * dt * gs.energy)[:, :, None]
    c = np.broadcast_to(np.eye(nb, occ, dtype=complex), (n, nb, occ)).copy()
    uh = u.conj().swapaxes(1, 2)
    excited, current = [], []
    for k in range(len(a) - 1):
        kick = np.exp(-0.5j * dt * (a[k] + a[k + 1]) * p)[:, :, None]
        c = half * (u @ (kick * (uh @ (half * c))))
        if observe and (k + 1) % observe == 0:
            excited.append(2 * gs.weight @ np.sum(np.abs(c[:, occ:]) ** 2, axis=(1, 2)))
            velocity = np.einsum("kb,kbo->k", p, np.abs(uh @ c) ** 2)
            current.append(2 * gs.weight @ velocity + 2 * occ * a[k + 1])
    final = 2 * gs.weight @ np.sum(np.abs(c[:, occ:]) ** 2, axis=(1, 2))
    return final, np.array(excited), np.array(current) / gs.volume


def density(excited, gs):
    """Excited electrons per cell to cm^-3."""
    return excited / gs.volume / 0.529177e-8**3
