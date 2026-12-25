# Filamentation femtoseconde dans la silice

Solveur, preuves et rapport autour de Couairon et al., PRB **71**, 125435 (2005).

| dossier | contenu |
|---|---|
| [`src/filament`](src/filament) | le solveur (numpy, scipy, numba ; CPU, 15–60 s par run) |
| [`tests`](tests) | signes, limites exactes, bilans, convergence |
| [`validation`](validation) | comparaison à [C05] et manip Nomarski 1030 nm |
| [`proofs`](proofs) | Lean 4 et Wolfram Language |
| [`docs/fiches`](docs/fiches) | une fiche par article et la table des constantes |
| [`docs/audit.md`](docs/audit.md) | ce qui était faux dans l'ancien solveur, ce que ça change |
| [`docs/algorithm.tex`](docs/algorithm.tex) | pseudo-code du solveur |
| [`report`](report) | rapport de septembre, notes, version révisée (ancien barré / nouveau en gros) |
| [`research`](research) | exploration TDDFT / SALMON |
| [`archive`](archive) | anciens solveurs et rapports |

## Utilisation

```bash
pip install -e ".[figures,test]"
pytest
```

```python
from filament import SILICA_800, Numerics, Pulse, simulate

pulse = Pulse(wavelength=800e-9, energy=1.1e-6, fwhm=160e-15, waist=1e-6, focus=75e-6)
r = simulate(pulse, SILICA_800, z_end=150e-6, numerics=Numerics(tolerance=2e-4))
print(r.transmission, r.peak_intensity.max() * 1e-4)   # W/cm²
r.save("run.npz")
```

Un terme s'éteint avec `terms=ALL_TERMS - {"avalanche"}`, un paramètre se change avec `dataclasses.replace(SILICA_800, tau_c=5e-15)`.

## Équation résolue

$$\hat U\,\partial_z\mathcal E = i\Big[\tfrac{\nabla_\perp^2}{2k}+\big(\hat U+\tfrac{\hat L}{2k}\big)\hat L\Big]\mathcal E
+ ik_0n_2\hat T^2\big[(1-f_R)I+f_R\,R*I\big]\mathcal E
-\tfrac{\sigma}{2}(1+i\omega_0\tau_c)\rho\,\mathcal E-\hat T\,\tfrac{W U_i}{2I}\,\mathcal E$$

$$\hat U=1+\tfrac{k'\Omega}{k},\quad \hat T=1+\tfrac{\Omega}{\omega_0},\quad \hat L=k(\omega_0+\Omega)-k-k'\Omega,\quad \Omega=-2\pi f$$
