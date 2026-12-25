# Auto-raidissement, focalisation spatio-temporelle, scission : cinq lettres

**Sert à** : fixer le **signe** de $T=1+\frac{i}{\omega_0}\partial_t$ (test `tests/test_signs.py`).

| Réf. | Modèle | Résultat | Milieu |
|---|---|---|---|
| **[R92a]** Rothenberg, OL **17**, 583 (1992) | NLSE + GVD normale | l'impulsion se scinde, collapse retardé ; terme de choc négligé | $P_{cr}=(1.22)^2\pi\lambda^2/32n_0n_2$ |
| **[R92b]** Rothenberg, OL **17**, 1340 (1992) | + focalisation spatio-temporelle, $k_z\simeq k(\Omega)-k_T^2/2k(\Omega)$ | énergie poussée vers l'arrière, **choc de queue** | Xe 40 atm, 600 nm, 50 fs |
| **[R96]** Ranka, Schirmer, Gaeta, PRL **77**, 3783 (1996) | NLSE, exp. | 1ʳᵉ observation de la scission, $P/P_{cr}\ge1.4$, lien avec le supercontinuum | BK7, 446 fs²/cm, 800 nm, 85–90 fs |
| **[RG98]** Ranka & Gaeta, OL **23**, 534 (1998) | NEE | impulsion **arrière** dominante au seuil, s'inverse plus haut | silice, 385 fs²/cm, 78 fs, 795 nm |
| **[G00]** Gaeta, PRL **84**, 3582 (2000) | NEE + MPA + plasma | choc à l'**arrière**, piédestal bleu, supercontinuum | saphir, $n_2$ = 3e-16, 70 fs |

$$\text{NEE :}\quad \partial_z\mathcal E=\frac{i}{2k}\Big(1+\frac{i}{\omega_0}\partial_\tau\Big)^{-1}\nabla_\perp^2\mathcal E-\frac{i\beta_2}{2}\partial_\tau^2\mathcal E+ik_0n_2\Big(1+\frac{i}{\omega_0}\partial_\tau\Big)|\mathcal E|^2\mathcal E$$

Sans dispersion : $\partial_zI+\frac{3n_2I}{c}\,\partial_\tau I=0$. Le sommet **retarde** ($v$ plus faible où $I$ est grand) : la pente se raidit à $\tau>0$.

**Test de signe** : avec $e^{-i\omega_0t}$, la composante $\Omega$ est $e^{-i\Omega t}$, donc $\hat{\mathcal E}(\Omega)=\int\mathcal E e^{+i\Omega t}dt$ : c'est `ifft` de numpy (ou `fft` avec $\Omega=-2\pi$`fftfreq`). Prendre `fft` avec $\Omega=+2\pi$`fftfreq` inverse le choc.
