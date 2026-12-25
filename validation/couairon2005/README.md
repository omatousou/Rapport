# Comparaison à Couairon et al. 2005

```bash
python validation/couairon2005/run.py runs/c05        # 15 cas, ~8 min sur 4 cœurs
python validation/couairon2005/compare.py runs/c05    # tableau + comparison.png
```

`article_curves.npz` : courbes numérisées des Figs 5, 8, 9, 10, 12 (`digitise.py`, précision ≈ 1 pixel, soit 2–3 % sur les axes log).

![comparaison](comparison.png)

| E (µJ) | I max article | solveur | ρ max article | solveur |
|---|---|---|---|---|
| 0.25 | 3.9e13 | 4.5e13 | 3.4e20 | 4.8e20 |
| 0.45 | 4.5e13 | 5.1e13 | 3.8e20 | 4.9e20 |
| 0.625 | 5.1e13 | 5.6e13 | 4.1e20 | 4.8e20 |
| 0.85 | 5.8e13 | 6.0e13 | 4.7e20 | 5.2e20 |
| 1.1 | 6.4e13 | 6.4e13 | 5.2e20 | 5.5e20 |
| 1.25 | 6.6e13 | 6.6e13 | 5.6e20 | 5.6e20 |

| grandeur | article | solveur |
|---|---|---|
| F > 1 J/cm², 0.45 µJ | 45–90 µm | 43–93 µm |
| F > 1 J/cm², 1.1 µJ | 25–110 µm | 26–114 µm |
| zone ρ > 1e20 cm⁻³, 1 µJ | 28 × 4.3 µm | 30 × 5.0 µm |
| T à 50 fs : 0.1 / 0.2 / 0.5 / 1 / 2 / 4 µJ | .91 / .89 / .76 / .67 / .55 / .46 | .88 / .82 / .73 / .64 / .53 / .43 |
| pertes à 1.1 µJ, totales / ionisation | .20 / .045 | .17 / .034 |

(W/cm², cm⁻³.) Aucun paramètre n'est ajusté en continu : deux choix discrets, ci-dessous.

## Ce que l'article ne dit pas et que ses courbes tranchent

**Masse dans σ.** $\sigma\propto 1/m$. L'article donne $m=0.64\,m_e$ pour Keldysh et $\rho_c=1.74\times10^{21}$ cm⁻³ (donc $m=m_e$) sans préciser celle de $\sigma$. À 1.1 µJ :

| | I max | ρ max | écart rms sur ρ(z) |
|---|---|---|---|
| $m=m_e$ | 6.8e13 | 9.2e20 | 0.27 dex |
| $m=0.64\,m_e$ | 6.4e13 | 5.5e20 | 0.17 dex |
| article | 6.4e13 | 5.2e20 | |

**Énergie étiquetée.** La Fig. 3 associe 6.88 MW à 1.1 µJ, soit $P=E/\tau_\mathrm{FWHM}$, alors que la Sec. III écrit $P=E/(t_p\sqrt{\pi/2})$. L'entrée des courbes de la Fig. 8 suit la première : énergie simulée = étiquette × 1.0645.

**Diviseur de β (Keldysh).** Texte : $\beta=\pi^2/4KE$, seul compatible avec $W\to\sigma_6I^6\rho_{at}$. Courbe de la Fig. 2 : mieux reproduite par $\pi^2/2KE$ (0.07 dex contre 0.11). Effet sur la propagation : I max +6 %, T inchangée. Le code garde 4 (`beta_divisor`).

## Reste ouvert

- **Fig. 10** : maximum de ρ comparable (4.1e20 contre 5.3e20), mais le front d'ionisation arrive 90 fs plus tôt dans le solveur. Sur la courbe de l'article, le front montant de $I(t)$ est une gaussienne non déformée de crête 1.7e13 W/cm² : c'est le faisceau *linéaire* vers $z\approx49$ µm, pas 57 µm, et c'est incompatible avec la Fig. 8. Ni le signe de $\hat T$, ni sa suppression n'expliquent l'écart.
- **Gain d'avalanche** : ×9 ici, « > 10 » dans l'article.
- **τc = 1 fs** : T = 0.45 (1.1 µJ, 160 fs), l'article annonce ≈ 0.30 pour 1 µJ sans préciser la durée.
- **W(3.5e13)** : 1.6e32 cité, 6.4e32 par la formule de l'article. Sa propre Fig. 2 donne ≈ 4.5e32.
- **Aval du foyer à 1.1 et 1.25 µJ** : I(z > 90 µm) jusqu'à 35 % au-dessus de l'article.

## Convergence (1.1 µJ)

| grille | I max | ρ max | T |
|---|---|---|---|
| $n_r=256,\ n_t=1024$ | 6.76e13 | 9.18e20 | 0.793 |
| $n_r=384$ | 6.78e13 | 9.17e20 | 0.793 |
| $n_t=2048$ | 6.77e13 | 9.16e20 | 0.793 |

(mesurée avec $m=m_e$ dans σ)
