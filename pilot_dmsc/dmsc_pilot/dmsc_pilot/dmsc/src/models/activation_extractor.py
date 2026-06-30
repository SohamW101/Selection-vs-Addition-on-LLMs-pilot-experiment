"""Activation extraction for Branch A.

Strategy
--------
We rely on HF's built-in ``output_hidden_states=True`` instead of registering
custom forward hooks. This is simpler, version-stable across HF releases, and
produces exactly the *post-block residual stream* we want:
    ``hidden_states[i]`` for ``i in 1..L`` is the output of block ``i-1``.

For each batch we:
1. Run a forward pass with ``output_hidden_states=True``.
2. For every block index ``i in [1..L]``, mean-pool over the *real* (non-pad)
   tokens to produce one ``d_model``-vector per sequence.
3. Stack into shape ``(B, L, d_model)`` and stream to the cache writer.

Memory: with B=8, L=24, T=512, d=2048 in bf16, each pass briefly holds
``B*T*(L+1)*d*2 bytes ≈ 800 MB`` of hidden states inside HF, then we discard.
Token-averaging keeps only ``B*L*d*2 ≈ 0.75 MB`` per step persistently.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .base_model import BaseModelBundle
from ..data.loaders import TokenizedExample
from ..utils.activation_cache import ActivationCacheIndex, ActivationCacheWriter


@dataclass
class ActivationExtractionResult:
    domain_id: str
    cache_index: ActivationCacheIndex
    n_sequences: int


def _collate(batch: List[TokenizedExample]) -> dict:
    return {
        "input_ids": torch.tensor([ex.input_ids for ex in batch], dtype=torch.long),
        "attention_mask": torch.tensor([ex.attention_mask for ex in batch], dtype=torch.long),
    }


@torch.no_grad()
def extract_activations(
    bundle: BaseModelBundle,
    examples: Sequence[TokenizedExample],
    cache_root: str,
    domain_id: str,
    batch_size: int = 8,
    dtype: str = "float16",
) -> ActivationExtractionResult:
    """Run the model on ``examples`` and stream layer-wise token-averaged
    activations to ``cache_root``."""
    n = len(examples)
    loader = DataLoader(list(examples), batch_size=batch_size, shuffle=False, collate_fn=_collate)

    writer = ActivationCacheWriter(
        root=cache_root,
        domain_id=domain_id,
        n_sequences=n,
        n_layers=bundle.n_layers,
        d_model=bundle.d_model,
        dtype=dtype,
    )

    for batch in loader:
        input_ids = batch["input_ids"].to(bundle.device)
        attn = batch["attention_mask"].to(bundle.device)

        out = bundle.model(
            input_ids=input_ids,
            attention_mask=attn,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        # out.hidden_states is a tuple of L+1 tensors of shape (B, T, d_model).
        hs = out.hidden_states  # length L+1
        assert len(hs) == bundle.n_layers + 1, (
            f"expected {bundle.n_layers + 1} hidden states (incl. embeddings); "
            f"got {len(hs)}"
        )

        # Token-averaged, masking out padding.
        mask = attn.unsqueeze(-1).to(hs[1].dtype)            # (B, T, 1)
        denom = mask.sum(dim=1).clamp(min=1.0)                # (B, 1)
        # Stack the L block outputs (skip the embeddings tensor at index 0)
        block_outs = torch.stack(hs[1:], dim=1)               # (B, L, T, d)
        # broadcast mask over L
        m = mask.unsqueeze(1)                                 # (B, 1, T, 1)
        summed = (block_outs * m).sum(dim=2)                  # (B, L, d)
        pooled = summed / denom.unsqueeze(1)                  # (B, L, d)

        writer.write_batch(pooled.detach().to("cpu", dtype=torch.float32).numpy())
        del out, hs, block_outs, summed, pooled

    idx = writer.close()
    return ActivationExtractionResult(domain_id=domain_id, cache_index=idx, n_sequences=n)
