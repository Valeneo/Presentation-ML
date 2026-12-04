# A miniature recreation of the HIV drug-resistance studies the review cites

A small, runnable version of the machine-learning work behind three papers cited in
Perez *et al.*, *Trends in Microbiology* 2026, *Machine learning methods to decipher the
evolutionary dynamics of microbial pathogens* — built on the **same public dataset those
authors used**, with the same task and smaller models.

**This is a worked example, not a study.** It makes no claims of its own and reports no
findings. It exists to show that the pipeline in those papers can be rebuilt and run on an
ordinary personal computer: real clinical data, a real protein language model, honest
cross-validation, in a few minutes. Run it and you produce the numbers yourself.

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

**Why both splits are included.** Steiner and Farquhar used random folds; Blassel split by
subtype because relatedness can confound the result. Running both here lets you see for
yourself what that choice does to the score on this dataset, rather than taking anyone's
word for it — including mine. Whatever you get is the answer; I am not claiming one.

## What you can try with it

1. **Do protein language model embeddings beat plain mutation features?** The review says
   results were "further improved by the use of pLM embeddings". Farquhar's own gain was
   +0.013 AUC over an XGBoost baseline — small, and dependent on attention-weighted
   pooling, which this does not implement. Run it and see what plain mean pooling gives.
2. **What does the split design do?** Of the 2,171 isolates only about 1,680 are distinct
   at a 2-mutation tolerance, so near-identical sequences can sit on both sides of a
   random split. Both splits are set up; compare them.

`python -m hivdr` writes `results/results.csv`, a summary table and two figures. That
folder is not tracked in git: the output is yours, from your run, not something shipped
with the repo.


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
| full run | about 6 minutes on an RTX 4060 laptop GPU; longer on CPU |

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
  XGBoost baseline of 0.955. So do not read a pLM win or loss here as evidence about
  protein language models in general — it is evidence about mean pooling.
- Nothing here is a result to cite. Scores from one cross-validated run on one dataset,
  with a simplified label, are a demonstration that the method runs, not a finding.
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
