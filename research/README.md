# Remplacer Keldysh par un calcul *ab initio*

Question : dans l'équation de propagation, $W_{PI}(I)$ vient de Keldysh avec deux paramètres effectifs ($U_i$, $m$) et un seul couple de bandes. Peut-on le calculer, d'abord dans le quartz α, puis dans le verre ?

## Ce qui a été calculé ici

Quartz α dans SALMON (LDA, 20×20×22 points, $\mathbf k$ $4^3$, 192 bandes), puis équations de Bloch *ab initio* sur ses bandes et ses éléments de matrice, potentiel figé ([`salmon/bloch.py`](salmon/bloch.py)) :

$$i\hbar\,\partial_t c_{n\mathbf k}=\varepsilon_{n\mathbf k}c_{n\mathbf k}+\frac{e}{m_e}A(t)\sum_m p_{nm}(\mathbf k)\,c_{m\mathbf k},\qquad \rho=\frac{2}{V}\sum_{\mathbf k}w_{\mathbf k}\sum_{n\in CB}\sum_{v}\lvert c^{(v)}_{n\mathbf k}\rvert^2$$

![Densité excitée](salmon/excitation.png)

**1. Contrôle contre SALMON.** 1.5 V/Å, 800 nm, 4 fs, même maillage $2^3$, électrons excités par maille :

| | |
|---|---|
| TDDFT complète | 0.0184 |
| SALMON, potentiel figé (`--frozen`) | 0.0205 |
| `bloch.py`, 192 bandes | 0.0216 |
| `bloch.py`, 128 / 96 / 64 bandes | 0.0190 / 0.0175 / 0.0143 |

La réponse Hartree-xc retire 11 %. La base, elle, converge lentement : 64 bandes perdent un tiers.

**2. Keldysh tient, avec d'autres paramètres.** Densité en cm⁻³ après 8 fs, champ crête dans le solide :

| $\mathcal E$ (V/Å) | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| *ab initio*, 400 nm | 2.0e18 | 1.9e19 | 9.1e19 | 7.4e20 | 2.6e21 |
| Keldysh / *ab initio* | 0.66 | 0.77 | 0.84 | 0.94 | 0.63 |
| *ab initio*, 800 nm | 9.4e16 | 2.5e18 | 1.7e19 | 2.1e20 | 1.3e21 |
| Keldysh / *ab initio* | 0.84 | 1.16 | 1.08 | 1.32 | 1.00 |

Ajustement : $U=7.1$ eV, $m=0.25\,m_e$ (0.11 dex rms). La vallée est longue : de (6.8 eV, 0.30) à (7.7 eV, 0.20) l'écart reste < 0.19 dex. Le bord de bande (gap direct LDA 5.96 eV, $m_c=0.43$ selon $z$) donne jusqu'à ×3 à 800 nm et ×10 à 400 nm : $U_{\rm eff}\approx E_g+1.1$ eV, pas $E_g$.

**3. Ce que ça implique pour le solveur.** En régime tunnel $W\propto e^{-B/\mathcal E}$, $B\propto m^{1/2}U^{3/2}$ :

| | $U$ (eV) | $m$ ($m_e$) | $m^{1/2}U^{3/2}$ |
|---|---|---|---|
| `src/filament`, d'après Couairon 2005 | 9 | 0.64 | 21.6 |
| Sato 2015, TDDFT TB-mBJ, ajusté | 9 | ≈ 0.45 | 18.2 |
| ici, décalé au gap de 9 eV | 9 + 1.1 | 0.25 | 16.0 |

Deux calculs indépendants donnent un exposant 16 à 26 % plus petit que la valeur usuelle. À $4\times10^{13}$ W/cm², 800 nm, cela multiplie $W_{PI}$ par 3 ($U=9$, $m=0.5$) à 5 ($U=10.1$, $m=0.25$). Rien n'a été reporté dans `src/filament` : le gap LDA est trop petit de 3 eV et le décalage de 1.1 eV est supposé transférable.

**4. Verre / quartz ≈ 2, à confirmer.** Trois échantillons de 36 atomes ([`amorphous/quench.py`](amorphous/quench.py), BKS, 2.20 g/cm³, sans défaut), 800 nm, à énergie de coupure égale (21 eV) :

| $\mathcal E$ (V/Å) | 0.5 | 0.75 | 1.0 | 1.5 | 2.0 |
|---|---|---|---|---|---|
| échantillon 0 | 3.0 | 2.0 | 1.9 | 2.3 | 1.9 |
| échantillon 0, coupure 44 eV | 3.6 | 2.1 | 2.0 | 1.7 | 1.2 |
| échantillon 2 | 4.2 | 2.4 | 2.3 | 2.4 | 1.6 |
| échantillon 4 | 6.5 | 3.7 | 3.1 | 3.1 | 2.2 |
| *quartz, maillage* $2^3$ *centré sur Γ* | 2.9 | 1.3 | 0.5 | 1.4 | 1.2 |

Les trois sont au-dessus du cristal, mais la dernière ligne montre que l'échantillonnage en $\mathbf k$ suffit à créer un facteur 0.5 à 2.9. Le signe est plausible (queues de bande), le facteur ne l'est pas encore.

**5. Désordre et harmoniques, modèle jouet.** Chaîne à deux bandes, 120 sites, 1700 nm ([`disorder/chain.py`](disorder/chain.py)). Désordre fort : excitation ×3.2 à 0.5 V/Å, ×1.5 à 1.4 V/Å, harmoniques 11 à 21 plus faibles de 1.3 à 2.5 ordres. Mêmes tendances que le silicium amorphisé (tableau plus bas), pas les nombres de SiO₂.

![Chaîne désordonnée](disorder/chain.png)

**Limites** : LDA ; grille 0.246 Å (gap 7.05 au lieu de 7.19 eV convergé, maillage décalé) ; verre classique non relaxé en DFT, 2 points $\mathbf k$ ; un seul point de contrôle en TDDFT ; cos² de 8 fs, un axe de polarisation. Indice statique à 56 bandes 1.57 (quartz) et 1.46 (verre), mesuré ≈ 1.54 et 1.45.

## Plan

| étape | calcul | sortie | critère d'arrêt |
|---|---|---|---|
| 1 | quartz α, SALMON, fonctionnelle TB-mBJ, $U$ et $m$ réajustés | $W(\mathcal E,\omega)$ pour 400, 515, 800, 1030 nm | gap optique ≈ 9 eV, grille 0.18 Å, maillage $\mathbf k$ convergé |
| 2 | mêmes points en TDDFT complète | écart au potentiel figé | < 20 % jusqu'à 2 V/Å (11 % mesuré à 1.5) |
| 3 | verre : trempe classique ou MLIP → relaxation Quantum ESPRESSO | ≥ 10 échantillons de ≥ 72 atomes | $S(q)$, angles Si–O–Si, gap moyen |
| 4 | étapes 1–2 sur le verre | $\langle W\rangle$, dispersion entre échantillons, courant $j(t)$ | dispersion < effet cherché |
| 5 | $\langle W\rangle$ tabulé dans `filament.keldysh.RateTable` | ρ(r,z), T, δφ(τ) | comparaison aux données |
| 6 | $\lvert\int \ddot P e^{i\omega t}\rvert^2$, même calcul | harmoniques quartz / verre | You et al. 2017 : même coupure ≈ 25 eV, ordres pairs dans le quartz seul |
| 7 | Maxwell–TDDFT 1D sur < 1 µm | propagation non perturbative locale | validation de l'enveloppe |

Pourquoi 5 et pas Maxwell–TDDFT partout : une boîte de filament fait $20\times20\times150\ \mu$m³ et une cellule de 9 atomes coûte déjà ~4×10³ s·cœur par impulsion de 4 fs (8 points $\mathbf k$).

La TDDFT adiabatique n'a **ni collisions, ni phonons, ni piégeage** : $\tau_c$, l'avalanche et les STE restent phénoménologiques. Elle remplace $W_{PI}$, pas le reste. Une version avec collisions électron-phonon *ab initio* existe depuis 2026 (tableau plus bas), testée sur le silicium.

## Lumière quantique, avec le même $W(I)$

Pour un vide comprimé intense (BSV) à un mode, d'intensité moyenne $\bar I$ :

$$P(I)=\frac{e^{-I/2\bar I}}{\sqrt{2\pi I\bar I}},\qquad \langle I^K\rangle=(2K-1)!!\,\bar I^K,\qquad \langle W\rangle=\int_0^\infty W(I)P(I)\,dI$$

$K=6$ : $11!!=10\,395$ en régime multiphotonique. Le gain chute quand $W$ ne suit plus $I^6$. Avec Keldysh (9 eV, 0.64 $m_e$, 800 nm), $\langle W\rangle/W(\bar I)$ ≈ 9×10³, 600 et 14 à $\bar I=10^{11}$, $10^{13}$ et $6\times10^{13}$ W/cm². Le calcul de $W(I)$ suffit donc pour prédire l'ionisation par BSV tant que chaque impulsion voit un champ classique.

## Bibliographie

Existence et références vérifiées dans OpenAlex. **†** : lu en texte intégral. Les autres : résumé ou extraits seulement, à relire avant de citer.

| sujet | référence | ce qu'on en tire |
|---|---|---|
| TDDFT, quartz † | Sato et al., PRB **92**, 205413 (2015), [1412.1445](https://arxiv.org/abs/1412.1445) | $E_x=AF^{5/4}e^{-B/\sqrt F}$, $B=4.0$ ajusté contre 4.2 par Keldysh ($m=1/2$, 9 eV) ; gap indirect TB-mBJ 7.6 eV, optique 9 eV ; seuil d'ablation calculé plus haut que mesuré |
| TDDFT vs Keldysh † | Yamada, Yabana, Eur. Phys. J. D (2019), [1807.02733](https://arxiv.org/abs/1807.02733) | comparaison à Keldysh faite pour le **silicium** ; pour le quartz, énergies TDDFT seules ($\mathbf k$ $4^3$, 0.18–0.30 Å, TB-mBJ). La queue spectrale d'une impulsion cos² crée une pente $I^1$ à bas champ |
| masse réduite | [SALMON, ISSP 2023](https://ma.issp.u-tokyo.ac.jp/wp-content/uploads/sites/3/2025/02/SALMON_AR2023_134-135.pdf) | bande de valence lourde, conduction 0.3 $m_e$ près de Γ |
| code | Noda et al., Comput. Phys. Commun. **235**, 356 (2019) ; SALMON 2.3, [2606.21125](https://arxiv.org/abs/2606.21125) | initialisation *divide and conquer* pour les grandes cellules |
| solides intenses | [2401.13417](https://arxiv.org/abs/2401.13417) | analyse systématique impulsion courte / solide |
| HHG, verre | You et al., Nat. Commun. **8**, 724 (2017), [doi](https://doi.org/10.1038/s41467-017-00989-4) | silice amorphe : coupure ≈ 25 eV comme le quartz, ordres impairs seuls, rendement ≈ 4× plus faible à fort champ |
| HHG, désordre | Chinzei, Ikeda, Phys. Rev. Res. **2**, 013033 (2020), [1905.05205](https://arxiv.org/abs/1905.05205) | partie cohérente ↓ |
| HHG, silicium amorphisé † | Purschke et al., [2511.14678](https://arxiv.org/abs/2511.14678) | H5 > 250 fois plus forte, H13 et au-delà éteintes ; gap 3.5 → 1.75 eV ; cohérence perdue en ≈ 5 mailles |
| HHG, liquides | Mondal et al., Nat. Phys. (2023), [doi](https://doi.org/10.1038/s41567-023-02214-0) ; [2212.04177](https://arxiv.org/abs/2212.04177) | coupure fixée par le libre parcours moyen, indépendante de λ ; plateau TDDFT de l'eau à 12.4 eV |
| attoseconde | Schiffrin et al., Nature **493**, 70 (2013), [doi](https://doi.org/10.1038/nature11567) ; Luu et al., Nature **521**, 498 (2015), [doi](https://doi.org/10.1038/nature14456) | conductivité de la silice × 10¹⁸ en 1 fs, réversible ; EUV cohérent jusqu'à 40 eV |
| structure du verre | El-Sayed et al., PRB **89**, 125201 (2014) ; Delhomme et al., [2611.04652](https://arxiv.org/abs/2611.04652) | gap moyen 8.9 eV ; ≈ 4×10¹⁹ cm⁻³ de sites piégeant spontanément un électron ; statistique HSE06 sur 200 verres sans défaut, états piégés 3.1–4.3 eV sous la bande de conduction |
| TDDFT + phonons | Nie et al., [2607.17265](https://arxiv.org/abs/2607.17265) | intégrales de collision électron-phonon dans la matrice densité ; silicium : 40 à 106 fs |
| potentiels MLIP | [2606.16385](https://arxiv.org/abs/2606.16385) ; Matlantis-PFP v8, [2603.11063](https://arxiv.org/abs/2603.11063) | échecs connus des trempes ; pas de $S(q)$ de SiO₂ publié trouvé pour PFP |
| BSV | Rasputnyi et al., Nat. Phys. (2024), [2403.15337](https://arxiv.org/abs/2403.15337) | HHG dans LiNbO₃, $g^{(n)}=(2n-1)!!$ |
| lumière structurée | [2601.12743](https://arxiv.org/abs/2601.12743) ; [PMC11296342](https://pmc.ncbi.nlm.nih.gov/articles/PMC11296342) | moment orbital conservé en HHG solide |

Aucun calcul *ab initio* d'ionisation en champ fort ou de HHG dans SiO₂ **amorphe** n'est sorti de ces recherches (web, alphaXiv) : c'est le trou à combler. L'absence de résultat n'est pas une preuve d'absence.

## Refaire les calculs

```bash
git clone --depth 1 https://github.com/SALMON-TDDFT/SALMON2
```

```bash
cmake -S SALMON2 -B build -DUSE_MPI=off -DCMAKE_BUILD_TYPE=Release -DCMAKE_Fortran_FLAGS="-O3 -march=native -fallow-argument-mismatch -ffree-line-length-none"
```

```bash
make -C build -j4 salmon
```

```bash
mkdir -p runs && cp -r SALMON2/testsuites/pseudo runs/
```

Contrôle de la section 1 (`--frozen` : potentiel figé) :

```bash
python salmon/sio2.py run --salmon $PWD/build/salmon --out runs/control --pseudo ../../pseudo --nk 2 2 2 --fields 1.5 --length 4
```

Sections 2 à 4 (≈ 11 Go et 40 min sur 4 cœurs pour le premier) :

```bash
python salmon/sio2.py run --salmon $PWD/build/salmon --out runs/quartz --pseudo ../../pseudo
```

```bash
python salmon/sio2.py run --salmon $PWD/build/salmon --out runs/centred --pseudo ../../pseudo --nk 2 2 2 --centred --nstate 60
```

```bash
python amorphous/quench.py --out runs/structures.npz
```

```bash
python salmon/sio2.py run --salmon $PWD/build/salmon --out runs/glass0 --pseudo ../../pseudo --glass runs/structures.npz --sample x0 --grid 34 34 34 --nk 2 1 1 --shift 0 0.25 0.25 --nstate 216
```

```bash
OPENBLAS_NUM_THREADS=1 python salmon/figure.py --quartz runs/quartz/gs --centred runs/centred/gs --glass runs/glass0/gs
```

 Pas de temps ≤ 1 as à 0.246 Å : à 1.25 as le calcul diverge.
