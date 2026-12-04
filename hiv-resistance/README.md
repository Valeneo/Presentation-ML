# A miniature of the HIV drug-resistance studies the review cites

A small, runnable version of the machine-learning work behind three papers cited in
Perez *et al.*, *Trends in Microbiology* 2026, *Machine learning methods to decipher the
evolutionary dynamics of microbial pathogens* — built on the **same public dataset those
authors used**, with the same task, smaller models, and one extra test they did not run.

It is a teaching-scale reproduction, not a replication of record. Every number it prints
comes from a real run on real clinical data; none of it is simulated.

---

## What the cited authors did, and what this does

| | Steiner 2020 (ref 45) | Farquhar 2026 (ref 46) | Blassel 2021 (ref 6) | **this repo** |
|---|---|---|---|---|
| Data | Stanford HIVdb, 2,112 protease | Stanford HIVdb, **2,171 protease** | UK HIVdb, 55,539 RT | Stanford HIVdb, **2,171 protease** |
| Label | PhenoSense fold change > 3.5 | clinical fold cutoffs | treatment-naive vs experienced | PhenoSense fold change ≥ 3.5 |
| Task | resistant / susceptible, per drug | resistant / susceptible, per drug | treated / untreated | resistant / susceptible, 8 PIs |
| Features | integer-encoded residues | **ESM-2 650M embeddings** vs binary mutation encoding | one-hot mutations | **ESM-2 35M embeddings** vs one-hot mutations |
| Models | MLP, CNN, bidirectional RNN | logistic regression, MLP, XGBoost, RF | **logistic regression, random forest**, naive Bayes | **logistic regression, random forest** |
| Metrics | accuracy, AUC, F1 | AUC | **balanced accuracy, Brier**, bootstrap CIs | balanced accuracy, AUC, **Brier, bootstrap CIs** |
| Split | 5-fold random | 5-fold random | **by subtype, to avoid phylogenetic confounding** | 5-fold random **and** by sequence similarity |

The headline comparison — protein language model embeddings against plain mutation
features — is Farquhar's. The models and the metrics are Blassel's. The dataset and the
fold-change cutoff are Steiner's.

**The one thing none of the three did together.** Steiner and Farquhar both used random
folds. Blassel split by subtype precisely because relatedness confounds the result. This
repo runs both splits on the same data and measures the difference. On this dataset the
difference turns out to be nil — see Results. A null result, reported as one.

## What it tests

1. **Do protein language model embeddings beat plain mutation features?** The review says
   results were "further improved by the use of pLM embeddings". Farquhar's own gain was
   +0.013 AUC over an XGBoost baseline.
2. **How much does an honest split change the answer?** Of the 2,171 isolates only about
   1,680 are distinct at a 2-mutation tolerance, so near-identical sequences sit on both
   sides of a random split.


## Results

One run, 6 minutes, RTX 4060 laptop GPU. Out-of-fold estimates over 5 folds, 8 protease
inhibitors, 2,171 isolates. Full table in `results/results.csv`.

Mean over the eight drugs:

| split | features | model | balanced accuracy | AUC | Brier |
|---|---|---|---|---|---|
| random | ESM-2 | logistic regression | 0.911 | 0.973 | 0.058 |
| grouped | ESM-2 | logistic regression | 0.910 | 0.974 | 0.058 |
| random | one-hot | random forest | 0.906 | 0.975 | 0.061 |
| grouped | one-hot | logistic regression | 0.906 | 0.966 | 0.068 |
| random | one-hot | logistic regression | 0.904 | 0.965 | 0.068 |
| grouped | one-hot | random forest | 0.903 | 0.975 | 0.063 |
| random | ESM-2 | random forest | 0.868 | 0.947 | 0.088 |
| grouped | ESM-2 | random forest | 0.863 | 0.946 | 0.090 |

Per drug, ESM-2 with logistic regression on the grouped split, with bootstrap 95% intervals:

| drug | n | resistant | balanced accuracy | AUC | Brier |
|---|---|---|---|---|---|
| NFV | 2133 | 1187 | 0.949 (0.941–0.959) | 0.985 | 0.039 |
| LPV | 1807 | 918 | 0.935 (0.924–0.945) | 0.984 | 0.047 |
| IDV | 2098 | 1011 | 0.933 (0.920–0.943) | 0.983 | 0.051 |
| SQV | 2084 | 869 | 0.930 (0.920–0.942) | 0.982 | 0.053 |
| ATV | 1505 | 766 | 0.923 (0.908–0.936) | 0.978 | 0.057 |
| DRV | 993 | 294 | 0.901 (0.875–0.920) | 0.975 | 0.061 |
| FPV | 2052 | 851 | 0.896 (0.881–0.911) | 0.969 | 0.070 |
| TPV | 1226 | 271 | 0.812 (0.781–0.834) | 0.935 | 0.089 |

### Three things this found

**1. The accuracy reproduces.** Mean AUC 0.97 sits where the cited papers report: Steiner's
CNNs averaged 0.968 AUC on the protease set, Farquhar's attention-pooled ESM-2 averaged
0.968 across all 18 drugs. A logistic regression on a 35M-parameter embedding gets there.
The task is, at this scale, not hard.

**2. The language model does not beat mutation counting.** Mean-pooled ESM-2 with logistic
regression reaches 0.911 balanced accuracy against 0.906 for one-hot mutations with a
random forest, and loses on AUC, 0.973 against 0.975. That is a tie, not an improvement.

This is the expected result and it matches the source: Farquhar's own mean-pooled ESM-2
with logistic regression scored 0.942 AUC, *below* their 0.955 XGBoost baseline. Their
headline +0.013 came from attention-weighted pooling, which this repo does not implement.
So the review's "results were further improved by the use of pLM embeddings" is true only
for a particular pooling design, and the plain version of the idea buys nothing here.

**3. The honest split changes nothing — a null result.** Holding out whole clusters of
near-identical sequences moved balanced accuracy by 0.002 on average, at most 0.012.

That was not what I expected, and it is worth stating plainly rather than burying. Two
likely reasons: 2,171 isolates still contain 1,680 distinct groups at a 2-mutation
tolerance, so most isolates have no near-twin to leak through; and protease resistance is
driven by a short list of well-known mutations that recur in unrelated isolates, so
removing relatives does not remove the signal.

**It does not follow that split design never matters.** It means this dataset and this task
are robust to it. A looser similarity threshold, a phylogeny-aware split, or a task where
the signal really is lineage-specific could all behave differently. Steiner and Farquhar
used random folds; on this evidence that choice did not cost them anything measurable.

![random vs grouped split](results/split_gap.png)


## Requirements

**Short version: Python 3.9+, about 4 GB of disk, and a network connection. A GPU is
optional. You do not need to install CUDA or cuDNN.**

| | Minimum | What this project actually uses |
|---|---|---|
| OS | Linux, macOS, or Windows (incl. WSL2) | developed on Linux |
| Python | 3.9 | 3.13 |
| RAM | 4 GB | ~2 GB peak |
| Disk | 4 GB free | 2.5 GB PyTorch + 130 MB model + 5 MB data |
| GPU | none required | NVIDIA, 2 GB video memory is plenty |
| Network | yes, for the first run | dataset 640 KB, model 130 MB |

### About CUDA, cuDNN and the NVIDIA driver

This trips people up, so to be explicit:

- **You do not install the CUDA toolkit.** The PyTorch pip wheel ships its own CUDA
  runtime.
- **You do not install cuDNN.** It is bundled in the same wheel.
- **The one thing that must come from NVIDIA is the GPU driver**, because a driver talks
  to hardware and cannot be shipped in a Python package.

| You have | What happens |
|---|---|
| no NVIDIA GPU | CPU build installed, everything works, just slower |
| GPU, driver ≥ 525 | CUDA 12.8 build (cuDNN 9 bundled) |
| GPU, driver 450–524 | CUDA 11.8 build, with a warning |
| GPU, driver < 450 | CPU build, with instructions to update the driver |

`scripts/setup.sh` detects which of these you are and picks for you. Driver floors are
NVIDIA's: CUDA 12.x needs ≥ 525.60.13 on Linux, CUDA 11.8 needs ≥ 450.80.02.

Installing the driver, if you want the GPU path:

```bash
# Ubuntu / Debian
sudo ubuntu-drivers autoinstall        # or: sudo apt install nvidia-driver-550
# Fedora
sudo dnf install akmod-nvidia
# Arch
sudo pacman -S nvidia
# WSL2 : install the driver on Windows, not inside the Linux environment
# Windows : https://www.nvidia.com/Download/index.aspx
```

Reboot, confirm with `nvidia-smi`, then re-run `scripts/setup.sh`.

### Python dependencies

Installed by the setup script from `requirements.txt`: `torch`, `transformers`, `numpy`,
`pandas`, `scipy`, `scikit-learn`, `matplotlib`, `pyyaml`, `requests`, `pytest`.

## Run it

```bash
git clone https://github.com/Valeneo/Presentation-ML.git
cd Presentation-ML/hiv-resistance

bash scripts/setup.sh          # detects your hardware, installs, downloads, tests
source .venv/bin/activate

python -m hivdr --check        # environment and data only, no training
python -m hivdr                # the full comparison -> results/
```

Options:

```bash
bash scripts/setup.sh --cpu          # force the CPU build
bash scripts/setup.sh --no-venv      # install into the current environment
bash scripts/setup.sh --skip-tests
bash scripts/download.sh             # re-fetch the data and model only (curl or wget)
make check | make test | make run | make clean
```

The setup script is safe to run twice; it reuses what is already there.

## Footprint

| | |
|---|---|
| dataset | 640 KB (downloaded once, cached) |
| ESM-2 35M model | 130 MB (HuggingFace cache) |
| embeddings cache | 4 MB |
| full run | 6 minutes measured on an RTX 4060 laptop GPU |

`make clean` removes the results and the embedding cache. The model lives in
`~/.cache/huggingface` and is shared with any other project that uses it.

To scale up towards Farquhar's setup, change one line in `config.yaml`:
`esm2_model: facebook/esm2_t33_650M_UR50D` (2.6 GB, their model), and add
`gradient_boosting` back under `models:`.

## The data

[Stanford HIV Drug Resistance Database](https://hivdb.stanford.edu/pages/genopheno.dataset.html),
protease-inhibitor genotype–phenotype dataset: 2,171 clinical isolates, 8 protease
inhibitors, each with a laboratory-measured PhenoSense fold-resistance value.

The file gives one column per protease position, holding `-` where the residue matches the
subtype B consensus and a letter where it differs. That allows a hard self-check: **no
single-letter entry may ever equal the consensus residue at that position.** `hivdr/reference.py`
runs it and `tests/test_data.py` asserts it — 19,870 entries, 0 violations. If the reference
sequence were wrong at even one position, the test fails and nothing runs.

### What the labels mean

A drug counts as resisted when the measured fold change is at or above `fold_cutoff`
(default 3.5, from Steiner 2020). Real clinical cutoffs are drug specific, and Farquhar
used those; a single cutoff is a simplification, and it is one line in `config.yaml`.

### What the splits mean

- **random** — stratified 5-fold, what Steiner and Farquhar used.
- **grouped** — isolates within `max_differences` mutations of each other are clustered by
  single linkage and whole clusters go to one fold. Single linkage is the conservative
  choice here: no two sequences closer than the threshold can be separated.

## Layout

```
hivdr/reference.py   consensus sequence + the self-check
hivdr/data.py        download, parse, reconstruct sequences, build labels
hivdr/features.py    one-hot mutations; ESM-2 embeddings (GPU, cached)
hivdr/splits.py      random vs similarity-grouped folds
hivdr/models.py      classifier registry — add one here
hivdr/evaluate.py    metrics + bootstrap confidence intervals
hivdr/pipeline.py    the drug x split x features x model grid
hivdr/report.py      summary table and figures
config.yaml          everything tunable
```


## If something goes wrong

| Symptom | Cause and fix |
|---|---|
| `python3 -m venv` fails on Debian/Ubuntu | `sudo apt install python3-venv` |
| `torch.cuda.is_available()` is False with a CUDA build | driver older than the build. Check `nvidia-smi`, update the driver, or just continue — the code falls back to CPU on its own |
| `nvidia-smi: command not found` | no driver installed. See the table above, or run with `--cpu` |
| CUDA out of memory | lower `features.batch_size` in `config.yaml`, or use the 35M model |
| HuggingFace download is slow or rate limited | set a token: `export HF_TOKEN=...`, or run `bash scripts/download.sh` once and work offline after |
| dataset download fails | Stanford HIVdb may be briefly down; the URL is in `scripts/download.sh`, you can fetch it by hand into `data/raw/` |
| reference check fails on start | the upstream file changed shape. That is the self-check doing its job; open an issue rather than editing the consensus to match |

## Honest limits

- One gene (protease) and one database. Farquhar notes Stanford HIVdb is the only source
  available, and that non-B subtype performance needs separate evaluation.
- Similarity grouping is a proxy for phylogeny, not a phylogeny. Blassel split by subtype;
  a tree-aware split would be better than both.
- A single fold-change cutoff, as above.
- Mean pooling over residues. Farquhar's gain depended on attention-weighted pooling;
  with mean pooling and logistic regression their ESM-2 AUC was 0.942, *below* their own
  XGBoost baseline of 0.955. Do not expect this repo to show a pLM win.
- Not for clinical use.

## References

Verified on PubMed; DOIs link to the source.

**The review being presented**

1. Perez MF, Zhukova A, Doig R, Gascuel O, Colijn C. Machine learning methods to decipher
   the evolutionary dynamics of microbial pathogens. *Trends in Microbiology*. 2026.
   [10.1016/j.tim.2026.10.006](https://doi.org/10.1016/j.tim.2026.10.006)

**The three studies this project is a miniature of** (numbers are the review's own reference numbers)

2. **[ref 45]** Steiner MC, Gibson KM, Crandall KA. Drug resistance prediction using deep
   learning techniques on HIV-1 sequence data. *Viruses*. 2020;12(5):560.
   [10.3390/v12050560](https://doi.org/10.3390/v12050560)
   — the dataset and the fold-change > 3.5 resistance cutoff.

3. **[ref 46]** Farquhar H. Protein language model embeddings improve HIV drug resistance
   prediction: a comprehensive benchmark with attention-based interpretability.
   *Bioinformatics*. 2026;42(5):btag260.
   [10.1093/bioinformatics/btag260](https://doi.org/10.1093/bioinformatics/btag260)
   — the pLM-against-mutation-encoding comparison, and the same 2,171 protease isolates.
   Their code: [hayden-farquhar/HIV-ESM-2](https://github.com/hayden-farquhar/HIV-ESM-2).

4. **[ref 6]** Blassel L, Tostevin A, Villabona-Arenas CJ, Peeters M, Hué S, Gascuel O.
   Using machine learning and big data to explore the drug resistance landscape in HIV.
   *PLoS Computational Biology*. 2021;17(8):e1008873.
   [10.1371/journal.pcbi.1008873](https://doi.org/10.1371/journal.pcbi.1008873)
   — the models (logistic regression, random forest), the metrics (balanced accuracy,
   Brier score, bootstrap intervals), and the argument for splitting on relatedness.

**The data**

5. Rhee SY, Gonzales MJ, Kantor R, Betts BJ, Ravela J, Shafer RW. Human immunodeficiency
   virus reverse transcriptase and protease sequence database. *Nucleic Acids Research*.
   2003;31(1):298–303. [10.1093/nar/gkg100](https://doi.org/10.1093/nar/gkg100)

6. Rhee SY, Taylor J, Wadhera G, Ben-Hur A, Brutlag DL, Shafer RW. Genotypic predictors of
   human immunodeficiency virus type 1 drug resistance. *PNAS*. 2006;103(46):17355–60.
   [10.1073/pnas.0607274103](https://doi.org/10.1073/pnas.0607274103)
   — the genotype–phenotype dataset used here.

**The model**

7. Lin Z, Akin H, Rao R, Hie B, Zhu Z, Lu W, et al., Rives A. Evolutionary-scale prediction
   of atomic-level protein structure with a language model. *Science*.
   2023;379(6637):1123–1130. [10.1126/science.ade2574](https://doi.org/10.1126/science.ade2574)
   — ESM-2. This repo uses the 35M checkpoint; Farquhar used 650M.

Data is used under the Stanford HIVdb terms; see
[hivdb.stanford.edu](https://hivdb.stanford.edu/pages/genopheno.dataset.html).


## Licence

MIT, see `../LICENSE`.
