# Vérifications formelles

```bash
cd proofs/lean && lake build                      # Lean 4.37.1, sans Mathlib
cd proofs/wolfram && wolframscript -file propagation.wl    # ou : mathics -f propagation.wl
```

**Lean** : tout compile, sans `sorry` ni axiome ajouté. **Wolfram** : les énoncés des trois scripts passent dans le noyau Wolfram 15.0.1 (déc. 2026) et dans Mathics3, l'interpréteur libre que la CI utilise. Les limites exactes de Keldysh demandent le noyau Wolfram ; Mathics les saute. `done[n]` échoue si un test ne s'est pas exécuté.

| énoncé | Lean | Wolfram |
|---|---|---|
| le `i` global devant $N(\mathcal E)$ dans [C05] rend le plasma amplificateur | `Signs` | |
| $(U+\hat L/2k)\hat L/U=(k(\omega)^2-k^2U^2)/2kU$ : [C05] (2) = [CM07] (47) | `Propagation` | `propagation` |
| $k'^2\Omega^2$ n'est pas « d'ordre supérieur » | `Propagation` | |
| Kerr SI ↔ $k_0n_2I$, exige $E=\tfrac12(\mathcal E e^{\cdots}+c.c.)$ | `Propagation` | `propagation` |
| deux formes de $\sigma$ ; perte d'ionisation $=WU_i$ | `Propagation` | |
| choc : $\partial_zI=-(3n_2I/c)\,\partial_tI$, énergie conservée | `Propagation` | `propagation` |
| faisceau gaussien focalisé, réponse Raman, $k''=361$ fs²/cm | | `propagation` |
| Keldysh, $\gamma\to\infty$, limites exactes : $\beta\to1$ (diviseur 4), $\gamma^2e^{-\alpha}\to e^2/16$, $\gamma^2(x\hbar\omega/U-1)\to1/4$ | | `keldysh` |
| $\gamma(3.5\times10^{13})=1$ ; $W\to\sigma_6I^6\rho_{at}$ ; même taux que `filament.keldysh` ($6.44\times10^{32}$ cm⁻³s⁻¹) | | `keldysh` |
| échange logistique exact, conservation $g+e+s=1$ | `Carriers` | `carriers_probe` |
| la déplétion $1-e$ (sans $s$) déborde | `Carriers` | |
| Strang d'ordre 2, Lie d'ordre 1, RK4, estimateur ERK4(3) | `Integrator` | |
| ordres d'holographie séparés $\iff\nu\ge3r$ ; $\sqrt3\,r$ insuffisant | `Holography` | |
| rapport plateau/creux de la sonde indépendant de ρ | `Probe` | `carriers_probe` |
| $n-n_0$ et non $n-1$ ; $\cos^2(\pi fx)$ oscille à $f$ | `Probe` | `carriers_probe` |

Ce que cela ne prouve pas : l'ordre de Strang est vérifié sur les coefficients de $h$ et $h^2$, pas sur le reste.
