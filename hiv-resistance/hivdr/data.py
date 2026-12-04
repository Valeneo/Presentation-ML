"""Download and parse the Stanford HIVdb genotype-phenotype datasets."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .reference import GENE_DRUGS, GENE_REFERENCE, validate_reference

log = logging.getLogger(__name__)

BASE_URL = "https://hivdb.stanford.edu/download/GenoPhenoDatasets"
FILES = {"PI": "PI_DataSet.txt"}

#: values that are not a resolved amino acid substitution
UNRESOLVED = {"-", "nan", "NaN", ""}
DELETION, INSERTION, STOP = ".", "~", "*"


def download(gene: str, raw_dir: Path, force: bool = False) -> Path:
    """Fetch the dataset file once and cache it under raw_dir."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / FILES[gene]
    if target.exists() and not force and target.stat().st_size > 0:
        log.info("using cached %s", target)
        return target
    url = f"{BASE_URL}/{FILES[gene]}"
    log.info("downloading %s", url)
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    target.write_bytes(response.content)
    log.info("saved %s (%d bytes)", target, target.stat().st_size)
    return target


def _resolve(value: str, wild_type: str) -> str:
    """One residue from a HIVdb cell.

    Mixtures ('IV') take the first listed amino acid. Deletions, insertions and stops
    are not representable in a fixed-length protein string, so they fall back to the
    consensus residue; `mutation_profile` records them separately.
    """
    value = str(value).strip()
    if value in UNRESOLVED:
        return wild_type
    letters = [c for c in value if c.isalpha()]
    if not letters:
        return wild_type
    return letters[0]


def load(gene: str, raw_dir: Path, force_download: bool = False) -> pd.DataFrame:
    path = download(gene, raw_dir, force=force_download)
    frame = pd.read_csv(path, sep="\t")
    report = validate_reference(frame, gene)
    if report["violations"]:
        raise ValueError(
            f"reference check failed for {gene}: {report['violations']} entries equal the "
            f"consensus residue ({report['offending_positions']}). The reference in "
            "hivdr/reference.py does not match this file."
        )
    log.info(
        "%s: %d isolates, %d positions, reference check passed (%d entries)",
        gene, len(frame), report["positions"], report["single_letter_entries"],
    )
    return frame


def position_columns(frame: pd.DataFrame) -> list[str]:
    cols = [c for c in frame.columns if c.startswith("P") and c[1:].isdigit()]
    return sorted(cols, key=lambda c: int(c[1:]))


def sequences(frame: pd.DataFrame, gene: str) -> pd.Series:
    """Reconstruct one protein sequence per isolate."""
    ref = GENE_REFERENCE[gene]
    cols = position_columns(frame)
    cells = frame[cols].astype(str).to_numpy()
    out = []
    for row in cells:
        out.append("".join(_resolve(v, ref[i]) for i, v in enumerate(row)))
    series = pd.Series(out, index=frame.index, name="sequence")
    assert series.str.len().nunique() == 1, "reconstructed sequences differ in length"
    return series


def mutation_profile(frame: pd.DataFrame, gene: str) -> pd.DataFrame:
    """Boolean matrix: one column per (position, amino acid) seen as a substitution."""
    ref = GENE_REFERENCE[gene]
    cols = position_columns(frame)
    records: dict[str, np.ndarray] = {}
    for i, col in enumerate(cols):
        wt = ref[i]
        values = frame[col].astype(str)
        for aa in sorted({c for v in values for c in v if c.isalpha()} - {wt}):
            key = f"{wt}{i + 1}{aa}"
            records[key] = values.str.contains(aa, regex=False).to_numpy()
        for mark, tag in ((DELETION, "del"), (INSERTION, "ins")):
            hits = values.str.contains(mark, regex=False).to_numpy()
            if hits.any():
                records[f"{wt}{i + 1}{tag}"] = hits
    profile = pd.DataFrame(records, index=frame.index).astype(np.int8)
    return profile.loc[:, profile.sum(axis=0) > 0]


def labels(frame: pd.DataFrame, gene: str, cutoff: float) -> pd.DataFrame:
    """Binary resistance per drug: fold-change >= cutoff. NaN where untested.

    A single generic fold cutoff is a simplification; clinical cutoffs are drug specific.
    See README, 'What the labels mean'.
    """
    drugs = GENE_DRUGS[gene]
    fold = frame[drugs].apply(pd.to_numeric, errors="coerce")
    binary = (fold >= cutoff).astype(float)
    return binary.where(fold.notna())


def build(gene: str, raw_dir: Path, cutoff: float, force_download: bool = False):
    frame = load(gene, raw_dir, force_download=force_download)
    return {
        "frame": frame,
        "sequences": sequences(frame, gene),
        "profile": mutation_profile(frame, gene),
        "labels": labels(frame, gene, cutoff),
        "seq_ids": frame["SeqID"].to_numpy(),
    }
