# Presentation ML

Companion code for a class presentation on:

Perez MF, Zhukova A, Doig R, Gascuel O, Colijn C. *Machine learning methods to decipher the
evolutionary dynamics of microbial pathogens.* Trends in Microbiology, 2026.
doi:10.1016/j.tim.2026.10.006

Two things live here.

## 1. [`hiv-resistance/`](hiv-resistance/) — a miniature of the studies the review cites

A small, runnable reproduction of the HIV drug-resistance work behind three of the review's
references, on the **same public dataset those authors used**: 2,171 clinical isolates from
the Stanford HIV Drug Resistance Database, 8 protease inhibitors, laboratory-measured
resistance.

It compares protein language model embeddings (ESM-2, from HuggingFace) against plain
mutation features, under a random split and a sequence-similarity split, and reports
balanced accuracy, AUC and Brier score with bootstrap confidence intervals.

One command sets it up from a bare machine, GPU or no GPU:

```bash
cd hiv-resistance && bash scripts/setup.sh
```

Results, requirements and the full method are in [its README](hiv-resistance/README.md).

## 2. [`pathogen_ml_framework.R`](pathogen_ml_framework.R) — the teaching script

A single annotated R script, in the style of a lab practical, that shows the same ideas on
simulated genomes: honest splits, baseline models, confidence intervals, and what data
leakage does to a score. Open it in RStudio and run it block by block.

Packages: `randomForest`, `e1071`, `pROC`.

```bash
Rscript pathogen_ml_framework.R
```

Everything you change is in the `SETTINGS` block at the top.

## Licence

MIT.
