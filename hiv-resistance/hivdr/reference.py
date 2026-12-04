"""HIV-1 subtype B consensus reference sequences used by the Stanford HIVdb tables.

The position columns of the HIVdb genotype-phenotype files hold '-' where the residue
matches this consensus, and a letter where it differs. That gives a hard self-check:
no single-letter entry may ever equal the consensus residue at the same position.
`validate_reference` runs it, and tests/test_data.py asserts it.
"""
from __future__ import annotations

CONSENSUS_B_PROTEASE = (
    "PQITLWQRPLVTIKIGGQLKEALLDTGADDTVLEEMNLPGRWKPKMIGGIGGFIKVRQYDQ"
    "ILIEICGHKAIGTVLVGPTPVNIIGRNLLTQIGCTLNF"
)

GENE_REFERENCE = {"PI": CONSENSUS_B_PROTEASE}

#: drugs present in each Stanford dataset file
GENE_DRUGS = {"PI": ["FPV", "ATV", "IDV", "LPV", "NFV", "SQV", "TPV", "DRV"]}

GENE_NAME = {"PI": "protease"}


def validate_reference(frame, gene: str) -> dict:
    """Check the consensus against the data. Returns a report; `violations` must be 0."""
    ref = GENE_REFERENCE[gene]
    cols = [c for c in frame.columns if c.startswith("P") and c[1:].isdigit()]
    cols = sorted(cols, key=lambda c: int(c[1:]))
    if len(cols) != len(ref):
        raise ValueError(f"{gene}: {len(cols)} position columns but reference is {len(ref)} aa")
    singles = violations = 0
    offenders: dict[str, int] = {}
    for i, col in enumerate(cols):
        wt = ref[i]
        for value in frame[col].astype(str):
            if len(value) == 1 and value.isalpha():
                singles += 1
                if value == wt:
                    violations += 1
                    offenders[col] = offenders.get(col, 0) + 1
    return {
        "gene": gene,
        "positions": len(cols),
        "single_letter_entries": singles,
        "violations": violations,
        "offending_positions": offenders,
    }
