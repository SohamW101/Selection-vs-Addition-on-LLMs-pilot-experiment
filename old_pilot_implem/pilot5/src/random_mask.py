"""
Random-mask control at matched sparsity.

Purpose: rule out a "sparsity artifact" — if a random 50%-sparse mask matches
Wanda, the supposed selection effect is just due to generic sparsity / noise
reduction, not domain-conditioned selection.

Per-output-row random masking (same structure as Wanda's unstructured prune).
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from tqdm.auto import tqdm


def _find_linears_in_block(block: nn.Module) -> Dict[str, nn.Linear]:
    return {n: m for n, m in block.named_modules() if isinstance(m, nn.Linear)}


@torch.no_grad()
def random_prune(
    model,
    sparsity: float = 0.50,
    seed: int = 0,
    verbose: bool = True,
) -> Dict:
    """
    Apply a uniform random unstructured mask (per output row) at the given
    sparsity to every Linear inside every decoder block. In-place.

    Returns achieved sparsity per block for sanity-checking.
    """
    assert 0.0 < sparsity < 1.0
    g = torch.Generator(device="cpu").manual_seed(seed)
    layers = model.model.layers
    per_block: List[float] = []

    for block_idx in tqdm(range(len(layers)), desc="[random] pruning blocks", disable=not verbose):
        block = layers[block_idx]
        zeroed, total = 0, 0
        for _, lin in _find_linears_in_block(block).items():
            W = lin.weight.data
            out_features, in_features = W.shape
            k = int(in_features * sparsity)
            if k <= 0:
                continue
            # Sample k distinct indices per row on CPU, then move to W.device.
            # Using argsort of random scores is the simplest correct route.
            scores = torch.rand(out_features, in_features, generator=g)
            _, idx = torch.topk(scores, k=k, dim=1, largest=False)
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask.scatter_(1, idx, True)
            mask = mask.to(W.device)
            W[mask] = 0
            zeroed += int(mask.sum().item())
            total += W.numel()
        per_block.append(zeroed / max(total, 1))

    return {
        "method": "random_mask",
        "target_sparsity": sparsity,
        "seed": seed,
        "per_block_sparsity_mean": float(sum(per_block) / len(per_block)),
        "per_block_sparsity": per_block,
    }
