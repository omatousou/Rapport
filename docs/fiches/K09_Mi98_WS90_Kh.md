# Fiches courtes

## [Mi98] Milam, *Review and assessment of measured values of the nonlinear refractive-index coefficient of fused silica*, Appl. Opt. **37**, 546 (1998)
$n_2$ = (3.6±0.64), (3.0±0.35), **(2.74±0.17)** ×10⁻¹⁶ cm²/W à 351, 527, **1053 nm**.
→ valeur du code à 1030 nm : bonne. [C05] prend 3.54 à 800 nm (calée sur la position du foyer), environ 25 % au-dessus de la tendance de Milam (~2.85 interpolé). La sonde à 515 nm voit $2n_2$ (XPM, polarisations parallèles) avec le $n_2$ à ~520 nm (3.0), pas 2.74.

## [K09] Kandidov, Shlenov, Kosareva, *Filamentation of high-power femtosecond laser radiation*, Quantum Electron. **39**, 205 (2009)
Vue d'ensemble : foyers mobiles, réservoir d'énergie, refocalisation, émission conique. Le choc d'enveloppe est à la **queue** (§ 3.1, § 6.1), ce qui recoupe [G00].

## [WS90] Williams & Song, *The self-trapped exciton*, J. Phys. Chem. Solids **51**, 679 (1990)
Quasi tout porte sur les halogénures alcalins ; SiO₂ n'est cité que comme cas rare d'un cristal non halogéné avec STE. À citer pour le **mécanisme** (barrière de Toyozawa, trou auto-piégé, STE précurseur de défaut), pas pour des constantes de la silice.

## [Kh] Khare, *Digital holography*, ch. 14
Hors axe, demi-bande objet $B$ : lobe central $|O|^2$ de largeur $4B$, donc séparation des ordres si
$$\nu_0=\frac{\sin\theta}{\lambda}\ge3B\tag{14.6}$$
Le rapport posait $\nu_0>\sqrt3\,r_f$ : insuffisant avec des disques de rayons $2r_f$ et $r_f$ (preuve : `Filament/Holography.lean`). Corriger aussi le décalage sub-pixel du pic de porteuse (éq. 14.7), sinon rampe de phase résiduelle.
