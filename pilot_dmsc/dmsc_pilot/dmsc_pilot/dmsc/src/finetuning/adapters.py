"""Adapter (IA³, LoRA-r) instantiation via the ``peft`` library.

Notes
-----
* IA³ targets ``key``, ``value``, and the FFN up-projection by default,
  matching the standard recipe; it is mathematically restricted to rescaling
  rows of the targeted weight matrices, i.e. it cannot introduce new
  directions. This is what we call the "span-preserving" arm.
* LoRA adds a rank-`r` low-rank update ``B A`` to the targeted matrices,
  whose column space lives in R^d (the full ambient space). For any `r > 0`
  it is in principle "span-extending".
* All four methods share the same target module *set* for the LoRA group;
  IA³'s narrower set is documented and intentional (the standard IA³ recipe).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from peft import IA3Config, LoraConfig, get_peft_model, TaskType


@dataclass
class AdapterInfo:
    name: str
    peft_kind: str
    n_trainable_params: int
    n_total_params: int

    def to_dict(self):
        return {
            "name": self.name,
            "peft_kind": self.peft_kind,
            "n_trainable_params": int(self.n_trainable_params),
            "n_total_params": int(self.n_total_params),
            "trainable_fraction": float(self.n_trainable_params) / float(self.n_total_params),
        }


def build_adapter_model(base_model, adapter_cfg) -> tuple[Any, AdapterInfo]:
    """Wrap ``base_model`` (a HF causal LM) with the configured PEFT adapter.

    Returns the PEFT-wrapped model and an :class:`AdapterInfo` record.
    """
    kind = adapter_cfg.peft_kind.lower()
    if kind == "ia3":
        cfg = IA3Config(
            task_type=TaskType.CAUSAL_LM,
            target_modules=list(adapter_cfg.target_modules),
            feedforward_modules=list(adapter_cfg.feedforward_modules),
        )
    elif kind == "lora":
        cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(adapter_cfg.r),
            lora_alpha=int(adapter_cfg.alpha),
            lora_dropout=float(adapter_cfg.get("lora_dropout", 0.0)),
            bias=str(adapter_cfg.get("bias", "none")),
            target_modules=list(adapter_cfg.target_modules),
        )
    else:
        raise ValueError(f"Unknown peft_kind: {kind!r}")

    model = get_peft_model(base_model, cfg)
    # Confirm exactly the adapter parameters are trainable
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    info = AdapterInfo(
        name=adapter_cfg.name,
        peft_kind=kind,
        n_trainable_params=n_trainable,
        n_total_params=n_total,
    )
    return model, info
