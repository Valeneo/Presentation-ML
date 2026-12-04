# Presentation ML

**A miniature recreation of three published HIV drug-resistance machine-learning studies,
small enough to run on an ordinary laptop.**

Teaching material for a class presentation on Perez *et al.*, *Trends in Microbiology* 2026,
[*Machine learning methods to decipher the evolutionary dynamics of microbial pathogens*](https://doi.org/10.1016/j.tim.2026.10.006).

This is an example, not a study. It makes no claims of its own. The point is that the
pipeline those authors describe — download a real clinical dataset, turn sequences into
features, train, cross-validate, score — is something you can rebuild and run yourself, on
your own machine, in a few minutes.

| | |
|---|---|
| **Recreates** | Steiner 2020 (review ref 45) · Farquhar 2026 (ref 46) · Blassel 2021 (ref 6) |
| **Same data they used** | Stanford HIV Drug Resistance Database — 2,171 clinical isolates, 8 protease inhibitors |
| **Same comparison** | ESM-2 protein language model embeddings vs plain mutation features |
| **Scaled down** | ESM-2 35M instead of 650M; two classifiers instead of six |
| **Runs on** | a laptop GPU in minutes, or a plain CPU with no GPU at all |

Nothing is simulated and nothing is pre-computed: the data is downloaded from Stanford on
first run, and every number you see, you generated.

---

## [`hiv-resistance/`](hiv-resistance/) — the recreation

```bash
git clone https://github.com/Valeneo/Presentation-ML.git
cd Presentation-ML/hiv-resistance
bash scripts/setup.sh      # detects your NVIDIA driver, picks the CUDA or CPU build,
                           # downloads the data and the model, runs the tests
source .venv/bin/activate
python -m hivdr            # writes a results table and two figures to results/
```

**You do not need to install the CUDA toolkit or cuDNN** — the PyTorch wheel ships both.
The only thing that must come from NVIDIA is the GPU driver, and without one the setup
installs the CPU build and everything still works. Minimum: Python 3.9, 4 GB disk, 4 GB RAM.

Method, requirements, troubleshooting and the reference list are in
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

The work being recreated, and the data and model it uses:

Steiner MC et al. *Viruses* 2020;12:560. [doi](https://doi.org/10.3390/v12050560) ·
Farquhar H. *Bioinformatics* 2026;42:btag260. [doi](https://doi.org/10.1093/bioinformatics/btag260) ·
Blassel L et al. *PLoS Comput Biol* 2021;17:e1008873. [doi](https://doi.org/10.1371/journal.pcbi.1008873) ·
Rhee SY et al. *Nucleic Acids Res* 2003;31:298 and *PNAS* 2006;103:17355 (Stanford HIVdb) ·
Lin Z et al. *Science* 2023;379:1123 (ESM-2).

Full citations with DOIs in [`CITATION.cff`](CITATION.cff) and
[hiv-resistance/README.md](hiv-resistance/README.md#references).
If you cite anything, cite those papers, not this repository.

## Licence

MIT. Teaching material. Not for clinical use.
