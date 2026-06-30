"""
Wanda-style domain-conditioned pruning.

Reference: Sun et al., "A Simple and Effective Pruning Approach for Large
Language Models" (locuslab/wanda). Metric:

    S_ij = |W_ij| * sqrt(sum_t ||X[:, j, t]||^2)

per Linear layer (q/k/v/o/gate/up/down inside each decoder block).
Unstructured pruning, per-output-row.

Single-pass calibration: hooks on all Linear layers across all blocks at once,
full model.forward() per calibration sample.  (Phase 3 used the same approach.)

CHANGES vs Phase 3 src/wanda.py
================================
* Calibration size is now controlled by the caller (see run_wanda.py).
  In Phase 3 the run script always padded the calibration to a constant
  256 items regardless of N, which made Wanda's results identical across
  every N value in the sweep (see ANALYSIS.md §1.3). Phase 4 supports
  two calibration modes — "strict" (calib = N) and "unlabeled" (calib =
  N + top-up to calib_target) — both run side-by-side.
* Returns the calibration size and the calibration mode in the diagnostics
  dict, so the result JSON makes it obvious which arm of the ablation a
  given run belongs to.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .data import MCQExample, format_question_only, format_full_prompt


class _ActivationAccumulator:
    """Accumulates the per-column squared L2 of inputs into a Linear layer."""

    def __init__(self, layer: nn.Linear):
        self.layer = layer
        self.dev = layer.weight.device
        self.columns = layer.weight.data.shape[1]
        self.scaler_row = torch.zeros(self.columns, device=self.dev,
                                      dtype=torch.float32)
        self.nsamples = 0

    def add_batch(self, inp: torch.Tensor) -> None:
        x = inp.detach()
        if x.ndim > 2:
            x = x.reshape(-1, x.shape[-1])
        elif x.ndim == 1:
            x = x.unsqueeze(0)
        n_new = x.shape[0]
        x = x.to(torch.float32)
        self.scaler_row *= self.nsamples / (self.nsamples + n_new)
        self.nsamples += n_new
        self.scaler_row += (x.pow(2).sum(dim=0)) / self.nsamples


def _find_linears(module: nn.Module) -> Dict[str, nn.Linear]:
    return {n: m for n, m in module.named_modules() if isinstance(m, nn.Linear)}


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
            f"Unknown wanda.calibration_text={calibration_text!r}; "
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
def wanda_prune(
    model,
    tokenizer,
    calib_examples: Sequence[MCQExample],
    dataset: str,
    sparsity: float = 0.50,
    max_seq_len: int = 512,
    device: str = "cuda",
    verbose: bool = True,
    calibration_text: str = "question_only",
    calib_mode_label: str = "strict",
) -> Dict:
    assert 0.0 < sparsity < 1.0
    model.eval()
    model.config.use_cache = False

    calib_ids = _build_calibration_inputs(
        calib_examples, tokenizer, dataset, max_seq_len,
        calibration_text=calibration_text,
    )

    layers = model.model.layers
    AccKey = Tuple[int, str]
    accs: Dict[AccKey, _ActivationAccumulator] = {}
    handles = []

    for block_idx, block in enumerate(layers):
        for name, lin in _find_linears(block).items():
            key: AccKey = (block_idx, name)
            acc = _ActivationAccumulator(lin)
            accs[key] = acc

            def make_hook(k: AccKey):
                def _hook(_mod, inp, _out):
                    accs[k].add_batch(inp[0])
                return _hook

            handles.append(lin.register_forward_hook(make_hook(key)))

    if verbose:
        print(f"[wanda] calibrating on {len(calib_ids)} samples "
              f"(mode={calib_mode_label}, calib_text={calibration_text}) ...")

    for ids in tqdm(calib_ids, desc="[wanda] calibrating", disable=not verbose):
        model(ids.unsqueeze(0).to(device))

    for h in handles:
        h.remove()

    per_block_sparsity: List[float] = []
    pbar = tqdm(range(len(layers)), desc="[wanda] pruning blocks",
                disable=not verbose)

    for block_idx in pbar:
        block = layers[block_idx]
        linears = _find_linears(block)

        zeroed, total = 0, 0
        for name, lin in linears.items():
            W = lin.weight.data
            scaler = accs[(block_idx, name)].scaler_row.to(W.device)
            metric = W.abs().float() * scaler.sqrt().unsqueeze(0)

            k = int(metric.shape[1] * sparsity)
            if k <= 0:
                continue
            _, idx = torch.topk(metric, k=k, dim=1, largest=False)
            mask = torch.zeros_like(metric, dtype=torch.bool)
            mask.scatter_(1, idx, True)
            W[mask] = 0
            zeroed += int(mask.sum().item())
            total  += W.numel()

        block_sparsity = zeroed / max(total, 1)
        per_block_sparsity.append(block_sparsity)
        pbar.set_postfix(sparsity=f"{block_sparsity:.3f}")

    return {
        "method": "wanda",
        "target_sparsity": sparsity,
        "per_block_sparsity_mean": float(sum(per_block_sparsity) / len(per_block_sparsity)),
        "per_block_sparsity": per_block_sparsity,
        "n_calib": len(calib_ids),
        "calibration_text": calibration_text,
        "calib_mode": calib_mode_label,
    }