# Presentation ML

**A miniature reproduction of three HIV drug-resistance machine-learning studies, on the
same public clinical dataset their authors used.**

Built for a class presentation on Perez *et al.*, *Trends in Microbiology* 2026,
[*Machine learning methods to decipher the evolutionary dynamics of microbial pathogens*](https://doi.org/10.1016/j.tim.2026.10.006).

| | |
|---|---|
| **Data** | Stanford HIV Drug Resistance Database — 2,171 clinical isolates, 8 protease inhibitors, laboratory-measured resistance |
| **Reproduces** | Steiner 2020 (review ref 45) · Farquhar 2026 (ref 46) · Blassel 2021 (ref 6) |
| **Compares** | ESM-2 protein language model embeddings vs plain mutation features |
| **And** | a random split vs a relatedness-aware split — the test none of the three ran |
| **Runs in** | 6 minutes on a laptop GPU, or on CPU with no GPU at all |

### What it found

1. **The accuracy reproduces.** Mean AUC 0.97 across the eight drugs, where the cited
   papers report 0.968.
2. **The language model does not beat mutation counting.** 0.911 balanced accuracy for
   ESM-2 against 0.906 for one-hot mutations, and it loses on AUC. A tie. This matches the
   source: Farquhar's gain needed attention-weighted pooling, which this does not use.
3. **The honest split changed nothing — a null result.** Holding out whole clusters of
   near-identical sequences moved balanced accuracy by 0.002 on average. Reported as a
   null rather than buried, with the likely reasons.

![random vs grouped split](hiv-resistance/results/split_gap.png)

---

## [`hiv-resistance/`](hiv-resistance/) — the project

```bash
git clone https://github.com/Valeneo/Presentation-ML.git
cd Presentation-ML/hiv-resistance
bash scripts/setup.sh      # detects your NVIDIA driver, picks the CUDA or CPU build,
                           # downloads data and model, runs the tests
source .venv/bin/activate
python -m hivdr            # the full comparison -> results/
```

**You do not need to install the CUDA toolkit or cuDNN** — the PyTorch wheel ships both.
The only thing that must come from NVIDIA is the GPU driver, and without one it installs
the CPU build and still works. Minimum: Python 3.9, 4 GB disk, 4 GB RAM.

Method, requirements, troubleshooting, per-drug results and the full reference list are in
[its README](hiv-resistance/README.md).

## [`pathogen_ml_framework.R`](pathogen_ml_framework.R) — the teaching script

A single annotated R script, in the style of a lab practical, showing the same ideas on
simulated genomes: honest splits, baseline models, confidence intervals, and what data
leakage does to a score when the dataset is built so that it bites.

```bash
Rscript pathogen_ml_framework.R      # needs randomForest, e1071, pROC
```

Everything you change is in the `SETTINGS` block at the top.

## References

Steiner MC et al. *Viruses* 2020;12:560. [doi](https://doi.org/10.3390/v12050560) ·
Farquhar H. *Bioinformatics* 2026;42:btag260. [doi](https://doi.org/10.1093/bioinformatics/btag260) ·
Blassel L et al. *PLoS Comput Biol* 2021;17:e1008873. [doi](https://doi.org/10.1371/journal.pcbi.1008873) ·
Rhee SY et al. *Nucleic Acids Res* 2003;31:298 and *PNAS* 2006;103:17355 ·
Lin Z et al. *Science* 2023;379:1123 (ESM-2).
Full list with DOIs in [hiv-resistance/README.md](hiv-resistance/README.md#references).

## Licence

MIT. Not for clinical use.
