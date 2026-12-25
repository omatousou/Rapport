# Manip Nomarski : pompe 1030 nm, 263 fs, 4 µJ, sonde 515 nm

```bash
python validation/nomarski_1030nm/run.py runs/nom            # 6 cas, ~5 min sur 4 cœurs
python validation/nomarski_1030nm/probe_curves.py runs/nom   # tableau + probe.png
```

$w_0=11.25$ µm en $z=0$, 3.87 µJ dans le verre, $P/P_{cr}\approx3.4$, sonde de 263 fs, NA 0.23, lecture en $z=150$ µm, $x=0$.

![sonde](probe.png)

| cas | OPL pic / creux / +2 ps (nm) | T min sonde | T pompe |
|---|---|---|---|
| référence ($m=m_e$, $\tau_c=1.7$ fs, $\tau_r=330$ fs) | 37 / −15.1 / +0.7 | 0.64 | 0.858 |
| ancien signe de $\Omega$ | 38 / −15.3 / +0.7 | 0.66 | 0.865 |
| $m=0.64\,m_e$ dans σ | 34 / −7.7 / +0.4 | 0.79 | 0.836 |
| $\tau_c=10$ fs | 53 / −4.7 / +0.3 | 0.77 | 0.947 |
| $\tau_r=150$ fs | 39 / −2.6 / +0.7 | 0.72 | 0.856 |
| sans STE | 37 / −17.0 / −0.1 | 0.64 | 0.860 |

Seuls repères expérimentaux présents dans le dépôt : OPL ≈ 15 nm, T ≈ 0.75 (notebook de l'ancien solveur).

- La référence donne le bon creux (−15 nm) et absorbe trop la sonde (0.64). $\sigma$ et $\tau_r$ se compensent : un seul point ne les sépare pas, **la courbe entière le ferait**.
- À fixer en premier : $\tau_r$, par la remontée après 300 fs. Puis $\sigma(\tau_c,m)$, par le couple (creux, T min).
- Plateau à +2 ps : < 1 nm avec les raies de [Ma97] à 515 nm (rapport plateau/creux −0.10 à piégeage complet), contre 5 nm dans l'ancien solveur, qui prenait une raie unique à 4.2 eV avec $f=1$. Un plateau mesuré nettement plus haut demanderait une force d'oscillateur plus grande que celle de [Ma97].

Pour comparer à la mesure : extraire $\delta\varphi(\tau)$ au pixel $(z=150,x=0)$ de la pile de frames et la mettre à côté de `curve()` dans `probe_curves.py`.
