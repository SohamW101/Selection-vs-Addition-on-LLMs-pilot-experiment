"""Base-model perplexity on each domain's validation split.

This number is the *control variable* in the partial Spearman analysis. Why:
if a high `R` value were simply a re-statement of "the model is bad at this
domain to begin with", then partialling out base PPL would erase the
correlation between `R` and the adaptation gap. We therefore must measure base
PPL using the **same loss mask** the adapters are evaluated under, so that the
control variable is comparable across domains.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch.utils.data import DataLoader

from ..data.loaders import TokenizedExample
from ..finetuning.trainer import _collate, _masked_lm_loss


@torch.no_grad()
def compute_base_ppl_on_val(model, val_examples: Sequence[TokenizedExample], batch_size: int, device) -> float:
    """Return validation cross-entropy (in nats / token) of the *unadapted* base
    model on the domain's validation split, using the same masked loss as
    Branch B."""
    model.eval()
    loader = DataLoader(list(val_examples), batch_size=batch_size, shuffle=False, collate_fn=_collate)
    total_loss = 0.0
    total_toks = 0.0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        lm_mask = batch["loss_mask"].to(device)
        out = model(input_ids=input_ids, attention_mask=attn, use_cache=False, return_dict=True)
        loss = _masked_lm_loss(out.logits, input_ids, lm_mask)
        ntok = float((lm_mask[:, 1:].sum()).item())
        total_loss += float(loss.item()) * ntok
        total_toks += ntok
    return total_loss / max(total_toks, 1.0)
