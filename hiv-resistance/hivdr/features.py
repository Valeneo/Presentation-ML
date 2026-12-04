"""Two ways to turn a protein sequence into numbers.

onehot : one column per observed substitution (what the classical papers use)
esm2   : mean-pooled embeddings from an ESM-2 protein language model on the GPU
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def device_report() -> dict:
    import torch

    info = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
    }
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return info


def esm2_embeddings(
    sequences: list[str],
    model_name: str = "facebook/esm2_t30_150M_UR50D",
    batch_size: int = 32,
    cache_dir: Path | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Mean-pooled per-sequence embeddings. Cached on disk, keyed by model and content."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    if cache_dir is not None:
        digest = hashlib.sha256(
            ("|".join(sequences) + model_name).encode()
        ).hexdigest()[:16]
        cache_path = cache_dir / f"esm2_{model_name.split('/')[-1]}_{digest}.npy"
        if cache_path.exists():
            log.info("using cached embeddings %s", cache_path)
            return np.load(cache_path)
    else:
        cache_path = None

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("embedding %d sequences with %s on %s", len(sequences), model_name, device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    if device == "cuda":
        model = model.half()

    out = []
    with torch.inference_mode():
        for start in range(0, len(sequences), batch_size):
            batch = sequences[start:start + batch_size]
            encoded = tokenizer(batch, return_tensors="pt", padding=True).to(device)
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            # drop BOS/EOS so padding and special tokens do not enter the mean
            mask[:, 0] = 0
            lengths = encoded["attention_mask"].sum(1)
            for i, length in enumerate(lengths):
                mask[i, length - 1] = 0
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            out.append(pooled.float().cpu().numpy())
            if start % (batch_size * 20) == 0:
                log.info("  %d/%d", start, len(sequences))

    embeddings = np.concatenate(out, axis=0)
    log.info("embeddings %s", embeddings.shape)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        log.info("cached to %s", cache_path)
    return embeddings
