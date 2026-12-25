"""Small amorphous SiO2 cells by a classical melt and quench (BKS potential, LAMMPS).

    pip install lammps numpy
    python quench.py --units 12 --seeds 8 --out structures.npz

Keeps only the defect-free samples: every Si has 4 O, every O has 2 Si. They are starting points;
a DFT relaxation (Quantum ESPRESSO) must follow before any quantitative use.
"""
import argparse

import numpy as np
from lammps import lammps

DENSITY = 2.20                                               # g/cm^3
MASS_UNIT = 60.084 / 0.602214                                # g/cm^3 * angstrom^3 per SiO2

SCRIPT = """
units metal
atom_style charge
boundary p p p
region box block 0 {L} 0 {L} 0 {L}
create_box 2 box
create_atoms 1 random {nsi} {s1} box overlap 1.8 maxtry 2000
create_atoms 2 random {no} {s2} box overlap 1.3 maxtry 2000
mass 1 28.0855
mass 2 15.9994
set type 1 charge 2.4
set type 2 charge -1.2
# BKS (van Beest 1990) + 30-6 short-range wall (Guissani and Guillot 1996), needed above 3000 K
pair_style hybrid/overlay buck/coul/long 5.5 8.0 mie/cut 5.5
pair_coeff 1 1 buck/coul/long 0.0 1.0 0.0
pair_coeff 1 2 buck/coul/long 18003.7572 0.205205 133.5381
pair_coeff 2 2 buck/coul/long 1388.7730 0.362319 175.0000
pair_coeff 1 1 mie/cut 0.0 1.0 30 6
pair_coeff 1 2 mie/cut 0.0066298 1.313635 30 6
pair_coeff 2 2 mie/cut 0.0022493 1.779239 30 6
kspace_style ewald 1.0e-5
minimize 0 1.0e-3 500 5000
velocity all create 5000 {s1}
timestep 0.001
fix 1 all nvt temp 5000 5000 0.1
run {melt}
unfix 1
fix 1 all nvt temp 5000 300 0.1
run {cool}
unfix 1
minimize 0 1.0e-4 2000 20000
"""


def quench(units, seed, melt, cool):
    side = (units * MASS_UNIT / DENSITY) ** (1 / 3)
    lmp = lammps(cmdargs=["-log", "none", "-screen", "none"])
    lmp.commands_string(SCRIPT.format(L=side, nsi=units, no=2 * units, s1=1000 + seed, s2=5000 + seed, melt=melt, cool=cool))
    n = lmp.get_natoms()
    x = np.array(lmp.gather_atoms("x", 1, 3)).reshape(n, 3)
    kind = np.array(lmp.gather_atoms("type", 0, 1))
    energy = lmp.get_thermo("pe") / units
    lmp.close()
    return side, np.mod(x / side, 1), kind, energy


def bonds(side, x, kind, cutoff=2.0):
    """Si-O bond vectors, lists per Si and per O."""
    d = x[kind == 1][:, None] - x[kind == 2][None]
    d = (d - np.round(d)) * side
    near = np.linalg.norm(d, axis=2) < cutoff
    return d, near


def angles(d, near):
    """O-Si-O and Si-O-Si angles in degrees."""
    def between(v):
        v = v / np.linalg.norm(v, axis=1)[:, None]
        return np.degrees(np.arccos((v @ v.T)[np.triu_indices(len(v), 1)]))
    tetra = np.concatenate([between(d[i, near[i]]) for i in range(len(d))])
    bridge = np.concatenate([between(d[near[:, j], j]) for j in range(d.shape[1])])
    return tetra, bridge


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--units", type=int, default=12)
    p.add_argument("--seeds", type=int, nargs=2, default=(0, 8))
    p.add_argument("--melt", type=int, default=20000)
    p.add_argument("--cool", type=int, default=200000)
    p.add_argument("--out", default="structures.npz")
    a = p.parse_args()
    good = {}
    for seed in range(*a.seeds):
        side, x, kind, energy = quench(a.units, seed, a.melt, a.cool)
        d, near = bonds(side, x, kind)
        perfect = np.all(near.sum(1) == 4) and np.all(near.sum(0) == 2)
        tetra, bridge = angles(d, near) if perfect else (np.zeros(1), np.zeros(1))
        r = np.linalg.norm(d[near], axis=1)
        print(f"seed {seed}: E {energy:.3f} eV/SiO2, Si-O {r.mean():.3f}+-{r.std():.3f} A, defect-free {perfect}, "
              f"O-Si-O {tetra.mean():.1f}+-{tetra.std():.1f}, Si-O-Si {bridge.mean():.1f}+-{bridge.std():.1f}", flush=True)
        if perfect:
            good[f"x{seed}"], good["kind"], good["side"] = x, kind, side
    np.savez(a.out, **good)


if __name__ == "__main__":
    main()
