# [CM07] Couairon & Mysyrowicz, *Femtosecond filamentation in transparent media*, Phys. Rep. **441**, 47–189 (2007)

**Sert à** : arbitrer les ambiguïtés de [C05]. Texte intégral cherchable : `docs/articles/CM07_…txt` (le PDF est un scan).

| Question | Réponse | Où |
|---|---|---|
| Où est le $i$ ? | sur Kerr seulement, pertes réelles négatives | éqs. 41–43 |
| Opérateur de choc | $T^2N_{Kerr}+N_{Plasma}+T\,N_{MPA}$ | éq. 48 |
| Terme linéaire | $\dfrac{i}{2k}\Big[\nabla_\perp^2+\dfrac{n^2\omega^2}{c^2}-k^2U^2\Big]$, sans approximation | éq. 47 |
| Plasma dispersif | $-\dfrac{k_0}{2n_0\rho_c}\dfrac{\omega_0\tau_c}{1+\omega^2\tau_c^2}(1+i\omega\tau_c)$ | éq. 49 |
| Déplétion | $\partial_t\rho=W(\rho_{at}-\rho)+\frac{\sigma}{U_i}\rho I$, et la **perte** porte le même $(\rho_{at}-\rho)$ | éqs. 50–51 |
| Kerr | $\chi^{(3)}=\tfrac43\varepsilon_0cn_2n_0^2$ avec $\mathcal E=\frac12\mathcal E e^{\dots}+c.c.$ | éq. 29 |
| $\beta$ de Keldysh | divisé par **4** (Keldysh 1965 : 2), en accord avec Tien 1999 | sous l'éq. 96 |
| $\gamma$ solide / gaz | $\omega_0\sqrt{m^*U_i}/eE$ / $\omega_0\sqrt{2mU_i}/eE$ | éqs. 91 / 76 |

**Dispersion de la littérature** : $\sigma_6$ silice 800 nm = 1.5e-71 (Li 1999) à 3e-67±0.9 (Lenzner 1998) s⁻¹cm¹²W⁻⁶, soit 4 décades ; gap 7.1 à 9 eV. *Aucune comparaison sim./exp. ne peut donc trancher un facteur 10 sur $W_{PI}$ sans calage indépendant* : c'est la motivation du volet TDDFT (`research/`).

**Numérique (§ 2.3)** : split-step Fourier ou Crank–Nicolson en $r$, non linéaire par Adams–Bashforth ou RK, $\rho$ par RK ou intégration directe. Résultats « sensitively depend » sur les paramètres.

**Physique utile (§ 4.2)** : claquage vs filamentation selon la focale (Nguyen 2003) ; type I (>0.1 µJ, OFI) / type II (>0.3 µJ, avalanche) ; creux court pompe+sonde puis plateau des porteurs (fig. 83c).
