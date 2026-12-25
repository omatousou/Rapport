# Rapport révisé

- `report_marked.pdf` : ancien texte barré en gris, nouveau texte en gros et en bleu.
- `report_clean.pdf` : la même source, corrections acceptées.

```bash
xelatex main.tex                                              # version annotée
xelatex -jobname clean '\def\cleanversion{}\input{main.tex}'  # version propre
```

Dans les sources, chaque correction est une paire `\old{...}` / `\new{...}` (`\oldeq` pour une équation, `\oldfig` pour une figure de l'ancien solveur). Pour refuser une correction : supprimer `\new{...}` et sortir le texte de `\old{...}`.

Les sections sans correction et les figures sont lues dans `../v1_september`.
