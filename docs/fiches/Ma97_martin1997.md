# [Ma97] Martin et al., *Subpicosecond study of carrier trapping dynamics in wide-band-gap crystals*, PRB **55**, 5799 (1997)

**Sert à** : indice vu par la sonde (`probe.py`), signature temporelle plasma → STE.

$$\varepsilon=1+\frac{e^2}{m\varepsilon_0}\frac{(N_0-N_{CB}-N_{tr})f_{12}}{\omega_{12}^2-\omega^2}-\frac{e^2}{\varepsilon_0}\frac{N_{CB}f_{CB}}{m^*(\omega^2+i\omega/\tau_{ep})}+\frac{e^2}{m\varepsilon_0}\sum_j\frac{N_{tr}f_j}{\omega_j^2-\omega^2-i\omega\gamma_j}+2n_0n_2I_p$$

$$\Delta\Phi=\frac{2\pi L}{\lambda}\,\mathrm{Re}(\sqrt{\varepsilon_2}-\sqrt{\varepsilon_1}),\qquad A=1-e^{-\frac{2L\omega}{c}|\mathrm{Im}\sqrt{\varepsilon_2}|}$$

$$\dot N_{CB}=N_0\sigma^{(4)}F_p^4-N_{CB}/\tau,\qquad \dot N_{tr}=+N_{CB}/\tau$$

> **Signe à lire** : l'éq. (2) du `.tex` recopié écrit le terme libre avec $+$ ; le texte dit qu'il est « always negative ». Le $-$ ci-dessus est obligatoire (Drude).

**Table II, SiO₂** : $n_2$ = 2e-16 cm²/W ; $N_0$ = 2.2e22 cm⁻³ ; $n$ = 4 ; $f_{CB}$ = 1 ; $m^*$ = 0.5 ; $1/\tau_{ep}$ = 1.5e15 s⁻¹ ($\tau_{ep}$ = 0.67 fs) ; $\tau$ = 150 fs ; STE : (5.2 eV, $f$ = 0.4, 1.5 eV) et (4.2 eV, $f$ = 0.15, 1 eV).

**Faits** : cinétique de piégeage indépendante de l'intensité ($\Rightarrow$ exponentielle, pas bimoléculaire) ; même constante en cristal et en silice amorphe ; $N<10^{19}$ cm⁻³ ; pas d'avalanche dans leur modèle ; croisement pompe-sonde 10°, mesure ponctuelle moyennée (≠ la manip 90° + Abel).

**Diagnostic direct** ($N_{CB}\to N_{tr}$ complet) : $\displaystyle\frac{\Delta n_{plateau}}{\Delta n_{creux}}=-\frac{m^*}{m}\,\omega^2\sum_j\frac{f_j}{\omega_j^2-\omega^2}$, indépendant de la densité. À 515 nm : voir `docs/audit.md`.
