"""Adapter training loop.

Design choices for fairness across methods (IA³ vs LoRA-r):
* Same optimizer (AdamW), same betas/eps/weight_decay/clip.
* Same scheduler (cosine + warmup).
* Same batch size, gradient accumulation, sequence length, total step count.
* Same evaluation cadence.
* Same loss formulation: causal-LM cross-entropy, with the per-token
  ``loss_mask`` from the dataset (so QA/code domains do not get an unfair boost
  from accidentally fitting the prompt span).

If the per-method LR sweep is enabled, we run the *same* grid of LRs for every
method on every domain×seed; the reported validation loss is the
LR-sweep-MIN. This is what removes the trivial "method X just had a worse LR"
confound.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ..data.loaders import TokenizedExample
from ..utils.logging_utils import get_logger
from ..utils.seeding import set_global_seed, worker_init_fn


@dataclass
class TrainingResult:
    domain_id: str
    method: str
    seed: int
    lr: float
    final_val_loss: float
    final_val_ppl: float
    history: List[Dict[str, float]] = field(default_factory=list)
    n_trainable_params: int = 0
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "method": self.method,
            "seed": self.seed,
            "lr": float(self.lr),
            "final_val_loss": float(self.final_val_loss),
            "final_val_ppl": float(self.final_val_ppl),
            "n_trainable_params": int(self.n_trainable_params),
            "history": self.history,
            "notes": self.notes,
        }


def _collate(batch: List[TokenizedExample]) -> dict:
    return {
        "input_ids": torch.tensor([ex.input_ids for ex in batch], dtype=torch.long),
        "attention_mask": torch.tensor([ex.attention_mask for ex in batch], dtype=torch.long),
        "loss_mask": torch.tensor([ex.loss_mask for ex in batch], dtype=torch.long),
    }


def _masked_lm_loss(logits: torch.Tensor, input_ids: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    """Causal-LM cross-entropy with a per-token mask.

    ``logits`` is the model's output of shape (B, T, V).  We shift so that
    position ``t`` predicts token ``t+1``; the loss mask is also shifted by
    one to match. Tokens whose mask is 0 do not contribute.
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = loss_mask[:, 1:].contiguous().float()

    # Cross-entropy per token, then masked mean.
    V = shift_logits.size(-1)
    flat_logits = shift_logits.view(-1, V)
    flat_labels = shift_labels.view(-1)
    flat_mask = shift_mask.view(-1)

    ce = torch.nn.functional.cross_entropy(flat_logits, flat_labels, reduction="none")
    ce = ce * flat_mask
    denom = flat_mask.sum().clamp(min=1.0)
    return ce.sum() / denom


@torch.no_grad()
def evaluate(model, val_examples: Sequence[TokenizedExample], batch_size: int, device) -> float:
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
        # Token-weighted accumulation so unequal-length batches don't bias the mean
        ntok = float((lm_mask[:, 1:].sum()).item())
        total_loss += float(loss.item()) * ntok
        total_toks += ntok
    return total_loss / max(total_toks, 1.0)


def train_one_run(
    *,
    model,
    tokenizer,
    train_examples: Sequence[TokenizedExample],
    val_examples: Sequence[TokenizedExample],
    optim_cfg,
    device,
    domain_id: str,
    method_name: str,
    seed: int,
    lr: float,
    log_dir: Path,
) -> TrainingResult:
    """Run a single (domain, method, seed, lr) training and return its result."""
    set_global_seed(seed)
    logger = get_logger(f"train.{domain_id}.{method_name}.s{seed}.lr{lr}", log_dir=log_dir)

    batch_size = int(optim_cfg.batch_size)
    grad_accum = int(optim_cfg.grad_accum)
    total_steps = int(optim_cfg.total_steps)
    warmup = int(optim_cfg.warmup_steps)
    eval_every = int(optim_cfg.eval_every_steps)
    clip = float(optim_cfg.grad_clip)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    logger.info(f"trainable params: {n_trainable:,}")

    optim = AdamW(
        trainable_params,
        lr=lr,
        betas=tuple(optim_cfg.betas),
        eps=float(optim_cfg.eps),
        weight_decay=float(optim_cfg.weight_decay),
    )

    # Cosine schedule with linear warmup
    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        progress = (step - warmup) / float(max(1, total_steps - warmup))
        return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793))).item()
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)

    g = torch.Generator(); g.manual_seed(seed)
    loader = DataLoader(
        list(train_examples), batch_size=batch_size, shuffle=True,
        collate_fn=_collate, generator=g, worker_init_fn=worker_init_fn,
        drop_last=True,
    )

    history: List[Dict[str, float]] = []
    step = 0
    accum = 0
    optim.zero_grad(set_to_none=True)
    epoch = 0
    model.train()
    train_iter = iter(loader)

    while step < total_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            epoch += 1
            train_iter = iter(loader)
            batch = next(train_iter)

        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)
        lm_mask = batch["loss_mask"].to(device)
        out = model(input_ids=input_ids, attention_mask=attn, use_cache=False, return_dict=True)
        loss = _masked_lm_loss(out.logits, input_ids, lm_mask) / grad_accum
        loss.backward()
        accum += 1
        if accum == grad_accum:
            torch.nn.utils.clip_grad_norm_(trainable_params, clip)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            accum = 0
            step += 1
            if step % max(1, eval_every) == 0 or step == total_steps:
                val_loss = evaluate(model, val_examples, batch_size, device)
                history.append({"step": int(step), "lr": float(sched.get_last_lr()[0]),
                                "train_loss_x_accum": float(loss.item() * grad_accum),
                                "val_loss": float(val_loss)})
                logger.info(f"step={step} lr={sched.get_last_lr()[0]:.2e} val_loss={val_loss:.4f}")
                model.train()

    final_val_loss = evaluate(model, val_examples, batch_size, device)
    final_ppl = float(torch.exp(torch.tensor(final_val_loss)).item())
    return TrainingResult(
        domain_id=domain_id,
        method=method_name,
        seed=seed,
        lr=float(lr),
        final_val_loss=float(final_val_loss),
        final_val_ppl=final_ppl,
        history=history,
        n_trainable_params=n_trainable,
    )
