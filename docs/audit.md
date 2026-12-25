# Audit du solveur précédent (`archive/solver_marche_tres_bien`)

Version auditée : celle de `main` au 2 septembre 2026. Chaque ligne a été vérifiée dans le code ou par le calcul ; la dernière colonne dit où est la correction ou la preuve.

La branche `claude/repository-access-5hefxt` ([PR 16](https://github.com/omatousou/rapport/pull/16), jamais fusionnée) corrigeait déjà les points **6** et **7**. Les points 1 à 5 et 8 y sont inchangés. Le rapport de septembre décrit cette branche, pas `main`.

## Erreurs

| # | défaut | conséquence | correction |
|---|---|---|---|
| 1 | $\Omega=+2\pi f$ avec `fft` alors que la porteuse est $e^{-i\omega_0t}$ | choc sur le front **avant**, dispersion d'ordre impair inversée | `grids.TimeGrid`, `tests/test_signs.py` |
| 2 | masque spectral et masque radial appliqués **à chaque pas** | coupures dépendantes de `Nz` : bord bas $0.16\to0.40\,\omega_0$, rayon utile $0.57\,R$ à 9000 pas | filtre une fois par terme source, absorbeur en m⁻¹ |
| 3 | déplétion $1-N_e/N_0$ sans $N_{STE}$ | sites remplis deux fois, d'où le `clamp` ([preuve](../proofs/lean/Filament/Carriers.lean)) | $g+e+s=1$ exact |
| 4 | ré-ionisation des STE sans coût pour le champ | bilan d'énergie ouvert | $W_sU_s$ dans les pertes |
| 5 | $\rho$ gelée pendant le pas, décalage d'un indice dans `_record` | ordre 1 en $z$, cartes ρ(z) décalées d'un plan | $\rho$ recalculée à chaque étage |
| 6 | $\hat L^2$ omis (rétabli dans la PR 16) | dispersion d'ordre $L^2/2kU$ manquante | `propagator._build_linear` |
| 7 | sonde : valence comptée en unités SiO₂ et non en électrons (×8 ; corrigé dans la PR 16) | plateau STE négatif à 515 nm avec le modèle de [Ma97] | `probe.ProbeModel` |
| 8 | énergies par somme à droite, noyau d'Euler exponentiel | ordre 1 en $\Delta t$ | quadrature de Hankel, échange logistique exact |

## Ce que chaque point change vraiment

- **Point 1** : très visible sur un choc isolé, presque rien sur les cas de [C05] à 160 fs (I max +2 %, ρ max +4–10 %), +27 % sur I max à 1030 nm en bout de boîte. **Ce n'est pas lui qui explique les écarts à [C05].**
- **Masse dans σ** : c'est elle. $m=m_e\to0.64\,m_e$ ramène ρ max de 9.2e20 à 5.5e20 (article : 5.2e20). Voir [`validation/couairon2005`](../validation/couairon2005/README.md).
- **À 1030 nm** l'avalanche domine dès la face d'entrée (9e19 cm⁻³ à 7e12 W/cm²) : le résultat dépend d'abord de $\sigma\propto\tau_c/m(1+\omega_0^2\tau_c^2)$, pas du taux de Keldysh. Voir [`validation/nomarski_1030nm`](../validation/nomarski_1030nm/README.md).

## Vérifié correct, inchangé

Taux de Keldysh ($\beta/4$, cusps compris), coefficient de Kerr et $\chi^{(3)}$, σ, perte $WU_i/2I$, $\hat T^2$ sur le Kerr et $\hat T$ sur la perte, Sellmeier, $k''$, $P_{cr}$, facteur 2 de l'XPM.

## Coquilles des articles

| où | imprimé | correct |
|---|---|---|
| [C05] Éqs (2)+(4) | $i$ devant $N(\mathcal E)$ entier | pertes réelles négatives, sinon le plasma amplifie ([preuve](../proofs/lean/Filament/Signs.lean)) |
| [C05] Éq. (4) | $R(\tau-t)$ | $R(t-\tau)$ |
| [C05] Sec. III / Fig. 3 | $P=E/(t_p\sqrt{\pi/2})$ / $P=E/\tau_{FWHM}$ | les courbes suivent la seconde |
| [C05] Sec. II | $W(3.5\times10^{13})=1.6\times10^{32}$ | sa Fig. 2 : ≈ 4.5e32, sa formule : 6.4e32 |

## Provenance des « mesures »

Les rapports creux/pic −0.219, plateau/creux −0.429 et l'écart 250 fs de `archive/solver_1630/RECETTE_ET_PLAN.md` viennent de la Fig. 1 de Mouskeftaras (autre pompe, autre géométrie), **pas de la manip Nomarski**. Le dépôt ne contient aucune courbe $\delta\varphi(\tau)$ mesurée : seulement deux ordres de grandeur notés dans le notebook, OPL ≈ 15 nm et T ≈ 0.75.
