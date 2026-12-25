"""SALMON inputs for SiO2: ground state, then one TDDFT run per peak field.

    python sio2.py write --out runs                       # alpha-quartz, write the input files
    python sio2.py run --salmon /path/to/salmon --out runs
    python sio2.py write --glass structures.npz --sample x0 \\
           --nk 2 1 1 --shift 0 0.25 0.25 --grid 34 34 34 --nstate 216

Units: angstrom, eV, fs. Pseudopotentials: Si_rps.dat and O_rps.dat of SALMON's testsuites/pseudo.
"""
import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

A, C = 4.913, 5.405                                   # lattice constants (angstrom)
CELL = np.array([[A, 0, 0], [-A / 2, A * 3**0.5 / 2, 0], [0, 0, C]])
U_SI, O_XYZ = 0.4697, (0.4135, 0.2669, 0.1191)        # P3_2 21, Si on 3a, O on 6c


def quartz():
    """Cell and reduced coordinates of alpha-quartz (primitive cell, 9 atoms)."""
    x, y, z = O_XYZ
    si = [(U_SI, 0, 0), (0, U_SI, 2 / 3), (-U_SI, -U_SI, 1 / 3)]
    o = [(x, y, z), (-y, x - y, z + 2 / 3), (y - x, -x, z + 1 / 3),
         (x - y, -y, -z), (y, x, 2 / 3 - z), (-x, y - x, 1 / 3 - z)]
    return CELL, [("Si", np.mod(p, 1), 1) for p in si] + [("O", np.mod(p, 1), 2) for p in o]


def glass(file, sample):
    """Cell and reduced coordinates of one sample of amorphous/quench.py."""
    d = np.load(file)
    return np.eye(3) * d["side"], [(("Si", "O")[k - 1], x, k) for x, k in zip(d[sample], d["kind"])]


def neighbours(cell, pos, cutoff=2.0):
    """Si-O distances below the cutoff, one list per Si atom. Check: four values near 1.61."""
    shifts = np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T
    out = []
    for name, p, _ in pos:
        if name == "Si":
            d = [np.linalg.norm((q - p + s) @ cell) for n, q, _ in pos if n == "O" for s in shifts]
            out.append(sorted(x for x in d if x < cutoff))
    return out


def namelist(theory, structure, pseudo, grid, nk, nstate, shift=(0, 0, 0), centred=False, xc="PZ", cval=None,
             pulse=None, dt=0.001, nt=None, nscf=300):
    cell, pos = structure
    if np.allclose(cell, np.diag(np.diag(cell))):
        vec = "  al(1:3) = " + ", ".join(f"{x:.8f}d0" for x in np.diag(cell))
    else:
        vec = "\n".join(f"  al_vec{i + 1}(1:3) = {v[0]:.8f}d0, {v[1]:.8f}d0, {v[2]:.8f}d0" for i, v in enumerate(cell))
    coor = "\n".join(f"  '{n}' {p[0]:.8f} {p[1]:.8f} {p[2]:.8f} {k}" for n, p, k in pos)
    text = f"""&calculation
  theory = '{theory}'
/
&control
  sysname = 'sio2'
/
&units
  unit_system = 'A_eV_fs'
/
&system
  yn_periodic = 'y'
{vec}
  nelem = 2
  natom = {len(pos)}
  nelec = {len(pos) // 3 * 16}
  nstate = {nstate}
/
&pseudo
  file_pseudo(1) = '{pseudo}/Si_rps.dat'
  file_pseudo(2) = '{pseudo}/O_rps.dat'
  izatom(1) = 14
  izatom(2) = 8
  lloc_ps(1) = 2
  lloc_ps(2) = 1
/
&functional
  xc = '{xc}'
{f"  cval = {cval}" if cval is not None else ""}
/
&rgrid
  num_rgrid(1:3) = {grid[0]}, {grid[1]}, {grid[2]}
/
&kgrid
  num_kgrid(1:3) = {nk[0]}, {nk[1]}, {nk[2]}
  dk_shift(1:3) = {shift[0]}, {shift[1]}, {shift[2]}
  yn_gamma_centered = '{'y' if centred else 'n'}'
/
&scf
  ncg = 4
  nscf = {nscf}
  threshold = 1.0d-8
/
"""
    if pulse:
        text += f"""&tgrid
  dt = {dt}d0
  nt = {nt}
/
&propagation
  yn_fix_func = '{'y' if pulse['frozen'] else 'n'}'
/
&emfield
  ae_shape1 = 'Acos2'
  E_amplitude1 = {pulse['field']:.6f}d0
  omega1 = {pulse['photon']:.5f}d0
  tw1 = {pulse['length']}d0
  epdir_re1(1:3) = {pulse['direction']}
/
&analysis
  projection_option = 'gs'
  out_projection_step = {pulse['every']}
/
"""
    else:                                             # energies and momentum matrix for bloch.py
        text += "&analysis\n  yn_out_tm = 'y'\n/\n"
    return text + f"&atomic_red_coor\n{coor}\n/\n"


def field(intensity, index=1.0):
    """Peak field (V/angstrom) of an intensity (W/cm^2) in a medium of the given index."""
    return np.sqrt(2 * intensity * 1e4 / (index * 299792458 * 8.8541878128e-12)) * 1e-10


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["write", "run"])
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--salmon", default="salmon")
    p.add_argument("--pseudo", default="../pseudo", help="folder with Si_rps.dat and O_rps.dat, seen from a run folder")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--grid", type=int, nargs=3, default=(20, 20, 22))
    p.add_argument("--nk", type=int, nargs=3, default=(4, 4, 4))
    # A single k point in an orthogonal cell makes SALMON use real orbitals: it then ignores the
    # shift without a word and cannot write the momentum matrix. Two points are the minimum.
    p.add_argument("--shift", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                   help="with --nk 2 1 1, shift 0 0.25 0.25 gives the points (+-1/4, 1/4, 1/4)")
    p.add_argument("--centred", action="store_true", help="put Gamma on the mesh, for the band edge")
    p.add_argument("--nstate", type=int, default=192, help="bloch.py needs about 70 eV of bands above the gap")
    p.add_argument("--glass", type=Path, help="structures.npz of amorphous/quench.py")
    p.add_argument("--sample", default="x0")
    p.add_argument("--xc", default="PZ")
    p.add_argument("--cval", type=float)
    p.add_argument("--fields", type=float, nargs="*", default=[], help="V/angstrom in the medium; none = ground state only")
    p.add_argument("--wavelength", type=float, default=800.0)
    p.add_argument("--length", type=float, default=10.0, help="full length of the cos^2 pulse (fs)")
    p.add_argument("--dt", type=float, default=0.001)
    p.add_argument("--frozen", action="store_true", help="keep the ground-state potential: must agree with bloch.py")
    a = p.parse_args()

    structure = glass(a.glass, a.sample) if a.glass else quartz()
    common = dict(structure=structure, pseudo=a.pseudo, shift=a.shift, centred=a.centred, grid=a.grid, nk=a.nk, nstate=a.nstate, xc=a.xc, cval=a.cval)
    gs = a.out / "gs"
    gs.mkdir(parents=True, exist_ok=True)
    (gs / "in").write_text(namelist("dft", **common))
    nt = int(round((a.length + 0.5) / a.dt))
    runs = []
    for f in a.fields:
        d = a.out / f"{'F' if a.frozen else 'E'}{f:.2f}_{a.wavelength:.0f}nm"
        d.mkdir(exist_ok=True)
        pulse = dict(field=f, photon=1239.84198 / a.wavelength, length=a.length, frozen=a.frozen,
                     direction="0.0d0, 0.0d0, 1.0d0", every=nt // 20)
        (d / "in").write_text(namelist("tddft_pulse", dt=a.dt, nt=nt, pulse=pulse, **common))
        runs.append(d)
    if a.action == "write":
        return

    def launch(d, threads):
        env = dict(os.environ, OMP_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS="1")
        with open(d / "in") as i, open(d / "out", "w") as o:
            subprocess.run([a.salmon], stdin=i, stdout=o, stderr=subprocess.STDOUT, cwd=d, env=env, check=True)

    if not (gs / "data_for_restart").exists():
        launch(gs, os.cpu_count())
    for d in runs:
        if not (d / "restart").exists():
            (d / "restart").symlink_to(Path("..") / "gs" / "data_for_restart")
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(lambda d: launch(d, max(1, os.cpu_count() // a.jobs)), runs))


if __name__ == "__main__":
    main()
