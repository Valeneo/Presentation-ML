# Presentation ML

A small, tunable R script that predicts a yes/no trait (for example drug resistance) from pathogen SNP data. It accompanies a class presentation on:

Perez MF, Zhukova A, Doig R, Gascuel O, Colijn C. *Machine learning methods to decipher the evolutionary dynamics of microbial pathogens.* Trends in Microbiology, 2026. doi:10.1016/j.tim.2026.10.006

## What it does
- Trains logistic regression, random forest and SVM (all in the paper's Box 1).
- Scores them with a **random split** and an **honest lineage split** (whole lineages held out), so you can see how much a random split flatters the result (leakage).
- Reports sensitivity, specificity, balanced accuracy, Brier score and AUC with bootstrap 95% confidence intervals.
- Plots the gap and lists the SNPs the random forest found important.

## Run
Open `pathogen_ml_framework.R` in RStudio and run it block by block (Ctrl+Enter), or:

    Rscript pathogen_ml_framework.R

Packages: `randomForest`, `e1071`, `pROC`. By default it uses simulated data, so it runs with no files.

## Tune
Everything you change is in the `SETTINGS` block at the top: folds, trees, SVM cost, bootstrap size, threshold.

## Use your own data
Set `USE_OWN_DATA <- TRUE` and provide:
- `features.csv`: one row per isolate (id in column 1), SNP columns coded 0/1.
- `labels.csv`: columns `isolate`, `label` (0/1), `lineage` (clade, lineage or patient id).

## Limits
The simulated data only demonstrate the mechanism; the numbers are not findings. Real labels need lab-confirmed phenotypes, and data licences and consent must be checked before sharing. Not for clinical use.

## Licence
MIT.
