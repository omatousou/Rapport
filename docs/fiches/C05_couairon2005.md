# [C05] Couairon, Sudrie, Franco, Prade, Mysyrowicz, *Filamentation and damage in fused silica induced by tightly focused femtosecond laser pulses*, PRB **71**, 125435 (2005)

**Sert à** : modèle de référence du solveur (`src/filament`), figures cibles de la validation.

## Équations

$$\hat U\,\partial_z\hat{\mathcal E}=i\Big[\frac{\nabla_\perp^2}{2k}+\Big(\hat U+\frac{\hat L}{2k}\Big)\hat L\Big]\hat{\mathcal E}+\widehat{N(\mathcal E)}\tag{2}$$

$$\hat U=1+\frac{\Omega}{k v_g},\qquad \hat L=\frac{n(\omega)\omega}{c}-k-\frac{\Omega}{v_g},\qquad T=1+\frac{i}{\omega_0}\partial_t$$

$$N=ik_0n_2T^2\Big[(1-f_R)|\mathcal E|^2+f_R\,(R*|\mathcal E|^2)\Big]\mathcal E-\frac{\sigma}{2}(1+i\omega_0\tau_c)\rho\,\mathcal E-\frac{T}{2}\frac{W_{PI}U_i}{|\mathcal E|^2}\mathcal E\tag{4}$$

$$\partial_t\rho=W_{PI}+\frac{\sigma}{U_i}\rho|\mathcal E|^2-\frac{\rho}{\tau_r}\tag{6}$$

$$R(t)=\Omega_R^2\tau_s\,e^{-t/\tau_d}\sin(t/\tau_s),\quad \Omega_R^2=\tau_s^{-2}+\tau_d^{-2},\qquad \sigma=\frac{ke^2}{n_0^2\omega_0^2\varepsilon_0 m}\,\frac{\omega_0\tau_c}{1+\omega_0^2\tau_c^2}$$

Conventions : $E=\mathrm{Re}[\mathcal E e^{i(kz-\omega_0t)}]$, $|\mathcal E|^2$ **est** l'intensité, $k_0=\omega_0/c$, $k=n_0k_0$, donc $\partial_t\to-i\Omega$ et $T\to1+\Omega/\omega_0$.

> **Coquille imprimée.** Lu à la lettre, (2)+(4) met un $i$ devant *tout* $N$ : on aurait $\mathrm{Re}[-i\frac{\sigma}{2}(1+i\omega_0\tau_c)]=+\frac{\sigma\omega_0\tau_c}{2}>0$, un plasma amplificateur. La forme ci-dessus (le $i$ sur Kerr seul) est celle de [CM07] éqs. 41–43. Preuve : `proofs/lean/Filament/Signs.lean`. De même $R(\tau-t)$ se lit $R(t-\tau)$ (causalité).

### Keldysh, éqs. (7)–(8)

$$W_{PI}=\frac{2\omega_0}{9\pi}\Big(\frac{\omega_0m}{\hbar\sqrt\Gamma}\Big)^{3/2}Q\,e^{-\alpha\langle x+1\rangle},\quad Q=\sqrt{\frac{\pi}{2K(\Xi)}}\sum_{n\ge0}e^{-n\alpha}\Phi\big(\sqrt{\beta(n+2\nu)}\big)$$

$$\gamma=\frac{\omega_0\sqrt{mU_i}}{eE},\ \Gamma=\frac{\gamma^2}{1+\gamma^2},\ \Xi=\frac1{1+\gamma^2},\ \alpha=\pi\frac{K(\Gamma)-E(\Gamma)}{E(\Xi)},\ \beta=\frac{\pi^2}{4K(\Xi)E(\Xi)},\ x=\frac2\pi\frac{U_i}{\hbar\omega_0}\frac{E(\Xi)}{\sqrt\Gamma},\ \nu=\langle x+1\rangle-x$$

$\langle\cdot\rangle$ partie entière, $\Phi$ Dawson, $K,E$ au **paramètre** $m=k^2$ (`scipy.special.ellipk`). Le 4 de $\beta$ est voulu (Keldysh 1965 : 2), voir [CM07] p. 85.

## Paramètres (silice, 800 nm)

| | | | |
|---|---|---|---|
| $n_0$ | 1.45 | $U_i$ | 9 eV |
| $k''$ | 361 fs²/cm | $m$ | 0.64 $m_e$ |
| $n_2$ | 3.54e-16 cm²/W ($P_{cr}$ = 1.98 MW) | $\tau_c$ | **10 fs** |
| $f_R,\tau_d,\tau_s$ | 0.18, 32 fs, 12 fs | $\tau_r$ | 150 fs |
| $\sigma_6$ | 9.6e-70 s⁻¹cm¹²W⁻⁶ | $\rho_{at}$ | 2.1e22 cm⁻³ |

Sellmeier : $B$ = (0.6962, 0.4079, 0.8975), $\lambda$ = (0.0684, 0.1162, 9.8962) µm.
Entrée : $t_p$ = 136 fs (160 fs FWHM) ou 42 fs (50 fs), $w_f$ = 1 µm, $z_f$ = 5.7 µm, départ à $d$ = 75 µm du foyer, $w_0=w_f\sqrt{1+d^2/z_f^2}$, $f=d+z_f^2/d$, $P_{in}=E/(t_p\sqrt{\pi/2})$.

## Cibles numériques

| Fig. | Cible |
|---|---|
| 2 | $W_{PI}(3.5\times10^{13})$ = 1.6e32 cm⁻³s⁻¹, $W_{MPI}$ = 3.7e34 |
| 7 | $F>1$ J/cm² : 45→90 µm (0.45 µJ), 25→110 µm (1.1 µJ) |
| 8 | $I_{max}=(5\pm0.5)\times10^{13}$ W/cm² jusqu'à 2 µJ |
| 9, 13 | $\rho$ sur l'axe 2–4e20 cm⁻³ ; zone >1e20 : 4.3 × 28 µm à 1 µJ |
| 10 | à $z$ = 57 µm, 1 µJ : avalanche multiplie $\rho$ par >10, ~30 % OFI / 70 % avalanche |
| 11–12 | pertes dominées par l'absorption plasma ; $\mathcal T$(1 µJ) ≈ 30 % ($\tau_c$ = 1 fs) → >70 % ($\tau_c$ = 10 fs) |

## À retenir
- $\tau_c$ est **le** bouton des pertes : $\sigma\propto\omega_0\tau_c/(1+\omega_0^2\tau_c^2)$, maximal à $\omega_0\tau_c=1$ (0.42 fs à 800 nm).
- Le modèle surestime $\mathcal T$ au-delà de ~1 µJ (dommage de type II, hors modèle).
- $\tau_r$ = 150 fs est un **puits** ($-\rho/\tau_r$) : l'électron piégé n'est pas suivi. Le STE est une extension ([M04], [Ma97]).
