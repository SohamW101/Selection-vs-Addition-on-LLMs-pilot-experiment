"""
SEAP (Sparse Expert Activation Pruning) — task-adaptive *structured* pruning
for transformer LLMs.

Reference
---------
Liang et al., "SEAP: Training-free Sparse Expert Activation Pruning Unlocks
the Brainpower of Large Language Models" (arXiv:2503.07605, 2024).
Official implementation: https://github.com/IAAR-Shanghai/SEAP

What SEAP is, in one paragraph
-------------------------------
SEAP is a training-free, *structured*, task-adaptive pruning method. It uses
a small task-specific calibration corpus to estimate per-channel activation
statistics (variance, second-moment) at two locations per decoder block:
the input to ``o_proj`` (= concatenated attention-head outputs, a proxy for
each head's contribution) and the input to ``down_proj`` (= the MLP
intermediate post-activation channel). It combines these with the column-
wise squared L2 norm of the corresponding output projection's weight to
score (a) every attention head and (b) every MLP intermediate channel.
Low-scoring heads/channels are then *zeroed out*, with the per-layer
sparsity budget either uniform, globally cost-weighted, or distributed via
a logistic schedule (deeper layers more sparse).

How this implementation differs from `src/wanda.py`
---------------------------------------------------
* Wanda in this repo is *unstructured* per-output-row magnitude×activation
  pruning across every Linear in every block. SEAP is *structured*: it
  zeroes whole attention heads and whole MLP channels — so the pruning is
  much coarser and the calibration step records different statistics.
* SEAP needs a per-layer sparsity *budget*, not just a global sparsity.
  This module supports three strategies: uniform, global (cost-weighted
  ranking across all heads + channels), and the logistic schedule from §2
  of the paper.
* Calibration is identical in spirit to Wanda's (same per-N strict /
  unlabeled top-up modes, same prompt formatters) — the only difference is
  what is *recorded* during the forward pass.

GQA handling
------------
The original SEAP code uses ``mask.repeat_interleave(head_dim)`` and
multiplies the same expanded mask into q_proj, k_proj and v_proj. That is
correct for MHA (Llama-2 7B), but Llama-3.1-8B uses Grouped Query
Attention with ``num_attention_heads=32`` and ``num_key_value_heads=8``,
so ``k_proj`` and ``v_proj`` have ``num_kv_heads*head_dim`` output rows,
*not* ``num_attention_heads*head_dim``. Naively applying a 32-element
expanded mask to k_proj would crash or silently corrupt weights.

The semantically correct interpretation of "this attention head is pruned"
under GQA is: that head's *query projection rows* are zeroed (so the head
attends to nothing, contributing zero to the o_proj input slice) AND the
corresponding columns of o_proj are zeroed (so even if the head had output
it would not flow forward). The K/V groups are *shared* across multiple Q
heads, so we only zero a K/V group when **all** Q heads that share it are
pruned. This implementation does exactly that.

This change is purely about correctness on GQA models — it does not weaken
the method (the pruned head still contributes nothing to the forward pass)
and it matches what the unstructured ``unstr=True`` mode in the official
code is conceptually doing on MHA models.

Soft (mask-by-zeroing) vs hard (remove rows) pruning
----------------------------------------------------
The rest of the pilot's evaluation / aggregation pipeline expects the
model's hidden / intermediate dimensions to be unchanged across runs
(content-likelihood scoring, comparisons across methods at matched
nominal sparsity, etc.). So SEAP here uses **soft masking**: weights are
multiplied by 0/1 boolean masks in-place, model shapes are preserved,
and the achieved parameter sparsity is reported as a diagnostic.
This matches the existing Wanda implementation, which also writes
``W[mask] = 0`` rather than physically removing rows.

Hyperparameters exposed (full sweep surface)
--------------------------------------------
score_method        : "WIFV" or "WIFN"
                      WIFV = var(activation_in) * ||W_col||²
                      WIFN = sqrt(E[activation_in²]) * ||W_col||²
sparsity_strategy   : "uniform" | "global" | "logistic"
sparsity            : target pruning ratio in (0, 1)
logistic_x0, logistic_k, logistic_lambda_scale
                    : parameters of  ρ_ℓ = Λ · σ(k·(x_ℓ − x₀))
                      with x_ℓ = ℓ / (L−1); Λ = lambda_scale · target_sparsity
                      such that the *average* layer sparsity == target.
                      (Paper defaults: x0=0.3, k=1, Λ=2·sparsity.)
protect_head, protect_tail
                    : number of leading / trailing layers held at zero
                      sparsity (paper recommends ≥1 trailing layer to
                      preserve the LM head's local context).
head_cost_weighting : whether the global strategy weights attention heads
                      by (4/3)·(hidden/num_heads) vs MLP channels by 1.0.
calibration_text    : "question_only" | "full_prompt"  (same as Wanda)
calib_mode          : "strict" | "unlabeled"            (same as Wanda)
calib_min, calib_target
                    : calibration-size floor / target  (same as Wanda)

Result diagnostics returned
---------------------------
* per-layer attention-head pruning rate (#pruned / #heads)
* per-layer MLP-channel pruning rate
* per-layer achieved parameter sparsity (cost-weighted)
* global cost-weighted sparsity and global naive parameter sparsity
* layer-wise sparsity allocation used (the actual ρ_ℓ vector)
* kept/total head and channel counts per layer
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple, Optional

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .data import MCQExample, format_question_only, format_full_prompt


# ---------------------------------------------------------------------------
# Calibration statistics (online running mean / var / E[x²]) per channel
# ---------------------------------------------------------------------------

class _OnlineStats:
    """
    Tracks per-channel running mean, variance (Welford-style merged update)
    and E[x²] of a Linear layer's *input*, accumulated over many forward
    passes / many tokens. All accumulation happens in float32 on the
    layer's device; the tensors are tiny (one vector per layer, length =
    in_features) so this has no meaningful memory cost.
    """

    def __init__(self) -> None:
        self.mean: Optional[torch.Tensor] = None     # [D]
        self.M2: Optional[torch.Tensor] = None       # [D]  (sum of squared deviations)
        self.sq_mean: Optional[torch.Tensor] = None  # [D]  E[x²]
        self.n: int = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        # x: arbitrary leading dims + last dim D
        if x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])
        elif x.ndim == 1:
            x = x.unsqueeze(0)
        x = x.detach().to(torch.float32)
        n_new = x.shape[0]
        if n_new == 0:
            return

        batch_mean = x.mean(dim=0)
        batch_sqmean = (x * x).mean(dim=0)
        batch_M2 = ((x - batch_mean) ** 2).sum(dim=0)

        if self.n == 0:
            self.mean = batch_mean.clone()
            self.M2 = batch_M2.clone()
            self.sq_mean = batch_sqmean.clone()
            self.n = n_new
            return

        # Welford / Chan merge.
        delta = batch_mean - self.mean
        total_n = self.n + n_new
        new_mean = self.mean + delta * (n_new / total_n)
        new_M2 = self.M2 + batch_M2 + (delta * delta) * (self.n * n_new / total_n)
        # E[x²] is a straight weighted average — no Welford trick needed.
        new_sqmean = (self.n * self.sq_mean + n_new * batch_sqmean) / total_n

        self.mean = new_mean
        self.M2 = new_M2
        self.sq_mean = new_sqmean
        self.n = total_n

    def variance(self) -> torch.Tensor:
        # Population variance — matches the official SEAP code which uses
        # an online estimator with Bessel-style correction that is identical
        # in the limit of large n. With n ≥ ~hundreds of tokens (always the
        # case here, since every calibration sample contributes hundreds of
        # token-vectors) the two are indistinguishable.
        if self.n <= 1:
            return torch.zeros_like(self.mean)
        return self.M2 / max(self.n - 1, 1)

    def e_xsq(self) -> torch.Tensor:
        return self.sq_mean


# ---------------------------------------------------------------------------
# Calibration: forward pass over the calibration set, recording per-layer
# activation stats at the two key locations (input to o_proj, input to down_proj)
# ---------------------------------------------------------------------------

_CALIB_FORMATTERS = {
    "question_only": format_question_only,
    "full_prompt": format_full_prompt,
}


def _build_calibration_inputs(
    examples: Sequence[MCQExample],
    tokenizer,
    dataset: str,
    max_seq_len: int,
    calibration_text: str,
) -> List[torch.Tensor]:
    if calibration_text not in _CALIB_FORMATTERS:
        raise ValueError(
            f"Unknown seap.calibration_text={calibration_text!r}; "
            f"expected one of {list(_CALIB_FORMATTERS)}.")
    formatter = _CALIB_FORMATTERS[calibration_text]
    out: List[torch.Tensor] = []
    for ex in examples:
        text = formatter(ex, dataset)
        ids = tokenizer(text, return_tensors="pt",
                        truncation=True, max_length=max_seq_len,
                        add_special_tokens=True).input_ids[0]
        out.append(ids)
    return out


@torch.no_grad()
def _collect_activation_stats(
    model: nn.Module,
    tokenizer,
    examples: Sequence[MCQExample],
    dataset: str,
    max_seq_len: int,
    calibration_text: str,
    device: str,
    verbose: bool,
) -> Tuple[List[_OnlineStats], List[_OnlineStats]]:
    """
    Returns (attn_stats_per_layer, mlp_stats_per_layer) where each element
    tracks the running stats of the *input* to ``o_proj`` (attention) and
    ``down_proj`` (MLP) respectively, accumulated over all calibration
    tokens across all calibration samples.
    """
    layers = model.model.layers
    L = len(layers)
    attn_stats = [_OnlineStats() for _ in range(L)]
    mlp_stats = [_OnlineStats() for _ in range(L)]

    handles = []
    for i, block in enumerate(layers):
        def make_attn_hook(i):
            def hook(_m, inp, _out):
                attn_stats[i].update(inp[0])
            return hook

        def make_mlp_hook(i):
            def hook(_m, inp, _out):
                mlp_stats[i].update(inp[0])
            return hook

        handles.append(block.self_attn.o_proj.register_forward_hook(make_attn_hook(i)))
        handles.append(block.mlp.down_proj.register_forward_hook(make_mlp_hook(i)))

    calib_ids = _build_calibration_inputs(
        examples, tokenizer, dataset, max_seq_len, calibration_text=calibration_text)

    if verbose:
        print(f"[seap] running calibration on {len(calib_ids)} samples ...")

    for ids in tqdm(calib_ids, desc="[seap] calibrating", disable=not verbose):
        model(ids.unsqueeze(0).to(device))

    for h in handles:
        h.remove()

    return attn_stats, mlp_stats


# ---------------------------------------------------------------------------
# Scoring (per-head, per-channel) — SEAP's WIFV / WIFN
# ---------------------------------------------------------------------------

def _column_sq_l2(weight: torch.Tensor) -> torch.Tensor:
    """||W[:, j]||² per column j  — i.e. (W²).sum(dim=0).  Returns [in_features]."""
    return (weight.float() ** 2).sum(dim=0)


def _layer_head_and_mlp_scores(
    block: nn.Module,
    attn_stat: _OnlineStats,
    mlp_stat: _OnlineStats,
    score_method: str,
    num_heads: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (head_scores [num_heads], channel_scores [intermediate_size]).

    Heads: aggregated by averaging the per-channel score across the
    head_dim channels that make up each head — this matches the official
    SEAP implementation (``.view(num_heads, head_dim).mean(dim=1)``).
    """
    o_w = block.self_attn.o_proj.weight.data       # [hidden, hidden]
    d_w = block.mlp.down_proj.weight.data          # [hidden, intermediate]
    o_col_sq = _column_sq_l2(o_w).to(attn_stat.mean.device if attn_stat.mean is not None else "cpu")
    d_col_sq = _column_sq_l2(d_w).to(mlp_stat.mean.device if mlp_stat.mean is not None else "cpu")

    if score_method == "WIFV":
        attn_per_chan = attn_stat.variance() * o_col_sq
        mlp_per_chan = mlp_stat.variance() * d_col_sq
    elif score_method == "WIFN":
        attn_per_chan = attn_stat.e_xsq().clamp_min(0.0).sqrt() * o_col_sq
        mlp_per_chan = mlp_stat.e_xsq().clamp_min(0.0).sqrt() * d_col_sq
    else:
        raise ValueError(f"Unknown seap.score_method={score_method!r}; "
                         f"expected 'WIFV' or 'WIFN'.")

    # Aggregate per-channel attention scores → per-head scores.
    H = num_heads
    assert attn_per_chan.numel() == H * head_dim, (
        f"o_proj input has {attn_per_chan.numel()} channels but "
        f"num_heads*head_dim = {H * head_dim}")
    head_scores = attn_per_chan.view(H, head_dim).mean(dim=1)
    return head_scores, mlp_per_chan


# ---------------------------------------------------------------------------
# Sparsity allocation strategies
# ---------------------------------------------------------------------------

def _uniform_alloc(
    num_layers: int,
    target_sparsity: float,
    protect_head: int,
    protect_tail: int,
) -> List[float]:
    out = [0.0] * num_layers
    eff = [i for i in range(num_layers)
           if i >= protect_head and i < num_layers - protect_tail]
    if not eff:
        return out
    # Distribute the *total* sparsity budget over effective layers so that
    # global average sparsity matches target_sparsity.
    s_eff = min(1.0, target_sparsity * num_layers / len(eff))
    for i in eff:
        out[i] = s_eff
    return out


def _logistic_alloc(
    num_layers: int,
    target_sparsity: float,
    x0: float,
    k: float,
    lambda_scale: float,
    protect_head: int,
    protect_tail: int,
) -> List[float]:
    """
    ρ_ℓ = Λ · σ(k · (x_ℓ − x₀)),   x_ℓ = ℓ / (L − 1)
    Λ is rescaled so that the *average* layer sparsity over the effective
    (non-protected) layers equals target_sparsity * num_layers /
    len(effective_layers). This means the global parameter budget is
    preserved (modulo protected layers) regardless of (x0, k).

    `lambda_scale` is an additional multiplicative knob on Λ that lets the
    user keep the *shape* fixed while running a sweep on absolute level.
    The default lambda_scale=None means "auto-rescale so the empirical
    mean matches the target". If lambda_scale is provided as a positive
    float, Λ = lambda_scale * target_sparsity (paper-style; defaults to 2
    in the paper) and *no* renormalisation is done.
    """
    eff = [i for i in range(num_layers)
           if i >= protect_head and i < num_layers - protect_tail]
    out = [0.0] * num_layers
    if not eff:
        return out

    if num_layers <= 1:
        xs = [0.0] * num_layers
    else:
        xs = [i / (num_layers - 1) for i in range(num_layers)]
    raw = [1.0 / (1.0 + math.exp(-k * (xs[i] - x0))) for i in range(num_layers)]

    if lambda_scale is None:
        # auto-rescale so the mean over effective layers hits the target.
        mean_raw_eff = sum(raw[i] for i in eff) / len(eff)
        target_eff_avg = target_sparsity * num_layers / len(eff)
        Lambda = (target_eff_avg / mean_raw_eff) if mean_raw_eff > 1e-9 else 0.0
    else:
        Lambda = float(lambda_scale) * float(target_sparsity)

    for i in eff:
        out[i] = max(0.0, min(1.0, Lambda * raw[i]))
    return out


def _global_alloc(
    head_scores_per_layer: List[torch.Tensor],
    mlp_scores_per_layer: List[torch.Tensor],
    target_sparsity: float,
    hidden_size: int,
    num_heads: int,
    head_cost_weighting: bool,
    protect_head: int,
    protect_tail: int,
) -> Tuple[List[float], List[float]]:
    """
    Globally rank all heads and all MLP channels across all (non-protected)
    layers by SEAP score, then keep the top-`(1 − target_sparsity)` fraction
    of *total parameter cost*. Returns (attn_sparsity_per_layer,
    mlp_sparsity_per_layer).

    Cost model (from the paper / official code):
        head_cost    = (4/3) · (hidden / num_heads)
        channel_cost = 1.0
    intuition: an attention head removed saves Q,K,V (3 rows) + O (1 col)
    of size head_dim each, weighted against MLP channels of cost 1 per slot.
    The (4/3) is a sanity-check ballpark — when head_cost_weighting=False
    we fall back to head_cost = channel_cost = 1 (rank by raw score).

    Sparsity for protected layers is forced to 0 and their heads/channels
    are taken out of the global ranking (so the *effective* budget is
    distributed only over non-protected layers).
    """
    L = len(head_scores_per_layer)
    eff = set(i for i in range(L)
              if i >= protect_head and i < L - protect_tail)

    head_dim = hidden_size // num_heads
    if head_cost_weighting:
        head_cost = (4.0 / 3.0) * (hidden_size / num_heads)
        chan_cost = 1.0
    else:
        head_cost = 1.0
        chan_cost = 1.0

    flat_scores: List[float] = []
    flat_cost: List[float] = []
    flat_kind: List[str] = []
    flat_layer: List[int] = []
    flat_local: List[int] = []

    total_cost_all = 0.0
    for li in range(L):
        h_scores = head_scores_per_layer[li]
        m_scores = mlp_scores_per_layer[li]
        # All heads/channels contribute to the *total* cost in the
        # denominator so the *global* parameter budget is honored even when
        # we don't prune protected layers.
        total_cost_all += head_cost * h_scores.numel() + chan_cost * m_scores.numel()
        if li not in eff:
            continue
        for h_idx in range(h_scores.numel()):
            flat_scores.append(float(h_scores[h_idx].item()))
            flat_cost.append(head_cost)
            flat_kind.append("head")
            flat_layer.append(li)
            flat_local.append(h_idx)
        for c_idx in range(m_scores.numel()):
            flat_scores.append(float(m_scores[c_idx].item()))
            flat_cost.append(chan_cost)
            flat_kind.append("chan")
            flat_layer.append(li)
            flat_local.append(c_idx)

    # Robust standardisation (median / IQR) — matches official code; makes
    # head and channel scores comparable on the same scale.
    if flat_scores:
        sc = torch.tensor(flat_scores)
        med = sc.median()
        iqr = (torch.quantile(sc, 0.75) - torch.quantile(sc, 0.25)).clamp_min(1e-9)
        sc = ((sc - med) / iqr).clamp(-3.0, 3.0)
        # Rank highest score = most important; we PRUNE the lowest scores.
        order = torch.argsort(sc, descending=True)
    else:
        order = torch.tensor([], dtype=torch.long)

    # Budget: keep top (1 − target_sparsity) of TOTAL global cost.
    target_keep_cost = (1.0 - target_sparsity) * total_cost_all
    # Account for protected layers' cost — those are always kept.
    protected_cost = total_cost_all - sum(flat_cost)
    needed_eff_keep_cost = max(0.0, target_keep_cost - protected_cost)

    keep_idx = set()
    running = 0.0
    for rank, sid in enumerate(order.tolist()):
        if running >= needed_eff_keep_cost:
            break
        keep_idx.add(sid)
        running += flat_cost[sid]

    # Reconstruct per-layer kept/total counts.
    kept_heads = [0] * L
    kept_chans = [0] * L
    total_heads = [head_scores_per_layer[li].numel() for li in range(L)]
    total_chans = [mlp_scores_per_layer[li].numel() for li in range(L)]
    for sid in range(len(flat_scores)):
        li = flat_layer[sid]
        kind = flat_kind[sid]
        if sid in keep_idx:
            if kind == "head":
                kept_heads[li] += 1
            else:
                kept_chans[li] += 1
    # Protected layers: keep everything.
    for li in range(L):
        if li not in eff:
            kept_heads[li] = total_heads[li]
            kept_chans[li] = total_chans[li]

    attn_sparsity = [
        max(0.0, 1.0 - (kept_heads[li] / max(total_heads[li], 1))) for li in range(L)
    ]
    mlp_sparsity = [
        max(0.0, 1.0 - (kept_chans[li] / max(total_chans[li], 1))) for li in range(L)
    ]
    return attn_sparsity, mlp_sparsity


# ---------------------------------------------------------------------------
# Mask materialisation per layer
# ---------------------------------------------------------------------------

def _mask_lowest(scores: torch.Tensor, sparsity: float) -> torch.Tensor:
    """Return a boolean keep-mask of the same shape as `scores`, with the
    `sparsity` fraction of *lowest* scores set to False (= prune)."""
    n = scores.numel()
    k = int(n * sparsity)
    keep = torch.ones(n, dtype=torch.bool, device=scores.device)
    if k <= 0:
        return keep
    _, idx = torch.topk(scores, k=k, largest=False)
    keep[idx] = False
    return keep


# ---------------------------------------------------------------------------
# Pruning application — GQA-safe soft masking
# ---------------------------------------------------------------------------

@torch.no_grad()
def _apply_block_pruning(
    block: nn.Module,
    head_keep: torch.Tensor,         # [num_heads],  bool
    chan_keep: torch.Tensor,         # [intermediate], bool
    head_dim: int,
    num_kv_heads: int,
) -> Dict[str, int]:
    """
    Soft-mask one decoder block. Returns a dict of {zeroed, total} weight
    element counts for diagnostics.

    Attention (GQA-aware):
        - q_proj rows for pruned head channels → zeroed.
        - o_proj cols for pruned head channels → zeroed.
        - k_proj / v_proj are only zeroed for a KV-group when *every*
          query head sharing that group is pruned (to avoid breaking
          KV groups that are partially live).
    MLP:
        - gate_proj rows for pruned channels → zeroed.
        - up_proj  rows for pruned channels → zeroed.
        - down_proj cols for pruned channels → zeroed.
    """
    device = block.self_attn.q_proj.weight.device
    head_keep = head_keep.to(device)
    chan_keep = chan_keep.to(device)

    num_heads = head_keep.numel()
    assert num_heads % max(num_kv_heads, 1) == 0, (
        f"num_heads ({num_heads}) must be a multiple of num_kv_heads ({num_kv_heads})")
    group_size = num_heads // max(num_kv_heads, 1)

    # Expanded mask over the hidden_size axis = num_heads * head_dim.
    expanded_keep_h = head_keep.repeat_interleave(head_dim)   # [hidden]

    # ---- Attention ----
    q_w = block.self_attn.q_proj.weight.data
    o_w = block.self_attn.o_proj.weight.data

    zeroed = 0
    total = 0

    # q_proj: shape [num_heads*head_dim, hidden]
    q_row_mask = expanded_keep_h.unsqueeze(-1)        # [num_heads*head_dim, 1]
    q_w.mul_(q_row_mask.to(q_w.dtype))
    zeroed += int((~expanded_keep_h).sum().item()) * q_w.shape[1]
    total += q_w.numel()

    # o_proj: shape [hidden, num_heads*head_dim]
    o_col_mask = expanded_keep_h.unsqueeze(0)          # [1, num_heads*head_dim]
    o_w.mul_(o_col_mask.to(o_w.dtype))
    zeroed += int((~expanded_keep_h).sum().item()) * o_w.shape[0]
    total += o_w.numel()

    # k_proj / v_proj: only zero a KV-group if every Q head sharing it is pruned.
    head_keep_groups = head_keep.view(num_kv_heads, group_size).any(dim=1)  # [num_kv_heads]
    expanded_keep_kv = head_keep_groups.repeat_interleave(head_dim)         # [num_kv_heads*head_dim]
    for proj in (block.self_attn.k_proj, block.self_attn.v_proj):
        w = proj.weight.data
        assert w.shape[0] == expanded_keep_kv.numel(), (
            f"k/v_proj has {w.shape[0]} rows but num_kv_heads*head_dim = "
            f"{expanded_keep_kv.numel()}")
        row_mask = expanded_keep_kv.unsqueeze(-1)
        w.mul_(row_mask.to(w.dtype))
        zeroed += int((~expanded_keep_kv).sum().item()) * w.shape[1]
        total += w.numel()

    # ---- MLP ----
    g_w = block.mlp.gate_proj.weight.data    # [intermediate, hidden]
    u_w = block.mlp.up_proj.weight.data      # [intermediate, hidden]
    d_w = block.mlp.down_proj.weight.data    # [hidden, intermediate]
    chan_row_mask = chan_keep.unsqueeze(-1)
    g_w.mul_(chan_row_mask.to(g_w.dtype))
    u_w.mul_(chan_row_mask.to(u_w.dtype))
    zeroed += int((~chan_keep).sum().item()) * g_w.shape[1]
    zeroed += int((~chan_keep).sum().item()) * u_w.shape[1]
    total += g_w.numel() + u_w.numel()

    chan_col_mask = chan_keep.unsqueeze(0)
    d_w.mul_(chan_col_mask.to(d_w.dtype))
    zeroed += int((~chan_keep).sum().item()) * d_w.shape[0]
    total += d_w.numel()

    return {"zeroed": zeroed, "total": total}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

@torch.no_grad()
def seap_prune(
    model,
    tokenizer,
    calib_examples: Sequence[MCQExample],
    dataset: str,
    sparsity: float = 0.20,
    *,
    score_method: str = "WIFV",
    sparsity_strategy: str = "logistic",
    logistic_x0: float = 0.3,
    logistic_k: float = 1.0,
    logistic_lambda_scale: Optional[float] = None,  # None = auto-rescale to hit target
    protect_head: int = 0,
    protect_tail: int = 1,
    head_cost_weighting: bool = True,
    calibration_text: str = "question_only",
    calib_mode_label: str = "strict",
    max_seq_len: int = 512,
    device: str = "cuda",
    verbose: bool = True,
) -> Dict:
    """
    Run SEAP on `model` in-place. Returns a diagnostics dict.

    See the module docstring for the meaning of each hyperparameter.
    """
    assert 0.0 < sparsity < 1.0
    assert score_method in ("WIFV", "WIFN")
    assert sparsity_strategy in ("uniform", "logistic", "global")

    model.eval()
    model.config.use_cache = False

    # --- 1. Calibration ----------------------------------------------------
    attn_stats, mlp_stats = _collect_activation_stats(
        model, tokenizer, calib_examples, dataset,
        max_seq_len=max_seq_len,
        calibration_text=calibration_text,
        device=device,
        verbose=verbose,
    )

    layers = model.model.layers
    L = len(layers)
    cfg = model.config
    hidden_size = int(cfg.hidden_size)
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    intermediate_size = int(cfg.intermediate_size)
    head_dim = hidden_size // num_heads

    # --- 2. Per-layer head + channel scores --------------------------------
    head_scores_per_layer: List[torch.Tensor] = []
    mlp_scores_per_layer: List[torch.Tensor] = []
    for li, block in enumerate(layers):
        h_sc, m_sc = _layer_head_and_mlp_scores(
            block,
            attn_stat=attn_stats[li],
            mlp_stat=mlp_stats[li],
            score_method=score_method,
            num_heads=num_heads,
            head_dim=head_dim,
        )
        head_scores_per_layer.append(h_sc.cpu())
        mlp_scores_per_layer.append(m_sc.cpu())

    # --- 3. Layer-wise sparsity allocation --------------------------------
    if sparsity_strategy == "uniform":
        rho = _uniform_alloc(L, sparsity, protect_head, protect_tail)
        attn_rho, mlp_rho = list(rho), list(rho)
        global_alloc_used = False
    elif sparsity_strategy == "logistic":
        rho = _logistic_alloc(L, sparsity,
                              x0=logistic_x0, k=logistic_k,
                              lambda_scale=logistic_lambda_scale,
                              protect_head=protect_head, protect_tail=protect_tail)
        attn_rho, mlp_rho = list(rho), list(rho)
        global_alloc_used = False
    elif sparsity_strategy == "global":
        attn_rho, mlp_rho = _global_alloc(
            head_scores_per_layer, mlp_scores_per_layer,
            target_sparsity=sparsity,
            hidden_size=hidden_size, num_heads=num_heads,
            head_cost_weighting=head_cost_weighting,
            protect_head=protect_head, protect_tail=protect_tail,
        )
        global_alloc_used = True
    else:
        raise AssertionError("unreachable")

    # --- 4. Build per-layer keep masks ------------------------------------
    per_block_diag: List[Dict] = []
    head_pr: List[float] = []
    chan_pr: List[float] = []

    pbar = tqdm(range(L), desc="[seap] pruning blocks", disable=not verbose)
    for li in pbar:
        h_sc = head_scores_per_layer[li]
        m_sc = mlp_scores_per_layer[li]

        h_keep = _mask_lowest(h_sc, attn_rho[li])
        c_keep = _mask_lowest(m_sc, mlp_rho[li])

        diag = _apply_block_pruning(
            layers[li],
            head_keep=h_keep, chan_keep=c_keep,
            head_dim=head_dim, num_kv_heads=num_kv_heads,
        )
        per_block_diag.append({
            "attn_sparsity": float(1.0 - h_keep.float().mean().item()),
            "mlp_sparsity": float(1.0 - c_keep.float().mean().item()),
            "param_zeroed": int(diag["zeroed"]),
            "param_total": int(diag["total"]),
            "param_sparsity": diag["zeroed"] / max(diag["total"], 1),
        })
        head_pr.append(per_block_diag[-1]["attn_sparsity"])
        chan_pr.append(per_block_diag[-1]["mlp_sparsity"])
        pbar.set_postfix(attn=f"{per_block_diag[-1]['attn_sparsity']:.2f}",
                         mlp=f"{per_block_diag[-1]['mlp_sparsity']:.2f}")

    # --- 5. Aggregate diagnostics -----------------------------------------
    total_zeroed = sum(d["param_zeroed"] for d in per_block_diag)
    total_params = sum(d["param_total"] for d in per_block_diag)
    naive_sparsity = total_zeroed / max(total_params, 1)

    # Cost-weighted "effective" sparsity (per official SEAP).
    head_cost = (4.0 / 3.0) * (hidden_size / num_heads)
    chan_cost = 1.0
    kept_cost = 0.0
    total_cost = 0.0
    for li in range(L):
        nh = num_heads
        nc = intermediate_size
        kh = nh * (1 - head_pr[li])
        kc = nc * (1 - chan_pr[li])
        kept_cost += head_cost * kh + chan_cost * kc
        total_cost += head_cost * nh + chan_cost * nc
    cost_weighted_sparsity = 1.0 - (kept_cost / max(total_cost, 1.0))

    return {
        "method": "seap",
        "target_sparsity": sparsity,
        "score_method": score_method,
        "sparsity_strategy": sparsity_strategy,
        "logistic_x0": logistic_x0,
        "logistic_k": logistic_k,
        "logistic_lambda_scale": logistic_lambda_scale,
        "protect_head": protect_head,
        "protect_tail": protect_tail,
        "head_cost_weighting": head_cost_weighting,
        "n_calib": int(attn_stats[0].n if attn_stats[0].n else 0),
        "n_calib_samples": len(calib_examples),
        "calibration_text": calibration_text,
        "calib_mode": calib_mode_label,
        "num_layers": L,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "attn_sparsity_per_layer": [round(x, 6) for x in head_pr],
        "mlp_sparsity_per_layer": [round(x, 6) for x in chan_pr],
        "per_block_sparsity_mean": float(sum(d["param_sparsity"] for d in per_block_diag) / max(L, 1)),
        "per_block_sparsity": [d["param_sparsity"] for d in per_block_diag],
        "param_naive_sparsity": float(naive_sparsity),
        "param_cost_weighted_sparsity": float(cost_weighted_sparsity),
        "global_alloc_used": global_alloc_used,
    }