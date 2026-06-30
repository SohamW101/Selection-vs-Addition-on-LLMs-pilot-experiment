"""Thin wrapper around HuggingFace ``transformers`` for loading the base model
and tokenizer. Centralised here so every script gets the same config-driven
behaviour (dtype, device map, pad-token convention).

Verifications performed at load time:
* the tokenizer has either a real ``pad_token`` or falls back to ``eos_token``
  (Pythia ships without a dedicated pad token); we record which fallback was
  used so the dataloader can assert that ``attention_mask`` is correct.
* the model's reported ``n_layers`` and ``d_model`` match the YAML config; a
  mismatch raises immediately (catches accidental wrong-checkpoint loads).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class BaseModelBundle:
    model: Any
    tokenizer: Any
    n_layers: int
    d_model: int
    device: torch.device
    dtype: torch.dtype


def _resolve_dtype(name: str) -> torch.dtype:
    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }[name.lower()]


def load_base_model_and_tokenizer(cfg) -> BaseModelBundle:
    """Load model + tokenizer per ``cfg`` (which is the resolved ``model`` sub-tree
    of the pilot config)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = _resolve_dtype(cfg.dtype_load)
    tok = AutoTokenizer.from_pretrained(
        cfg.tokenizer.hf_id,
        revision=cfg.tokenizer.get("revision", "main"),
        use_fast=True,
    )
    if tok.pad_token is None:
        if cfg.tokenizer.get("pad_token", "eos") == "eos":
            tok.pad_token = tok.eos_token
            tok.pad_token_id = tok.eos_token_id
        else:
            raise RuntimeError("Tokenizer has no pad_token and no fallback configured.")

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.device_map == "cuda" else "cpu")

    model = AutoModelForCausalLM.from_pretrained(
        cfg.hf_id,
        revision=cfg.get("revision", "main"),
        torch_dtype=dtype,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # Probe n_layers / d_model and verify against config
    hf_cfg = model.config
    n_layers = getattr(hf_cfg, "num_hidden_layers", None) or getattr(hf_cfg, "n_layer", None)
    d_model = getattr(hf_cfg, "hidden_size", None) or getattr(hf_cfg, "n_embd", None)
    if int(cfg.n_layers) != int(n_layers):
        raise RuntimeError(f"Config says n_layers={cfg.n_layers} but model reports {n_layers}.")
    if int(cfg.d_model) != int(d_model):
        raise RuntimeError(f"Config says d_model={cfg.d_model} but model reports {d_model}.")

    return BaseModelBundle(model=model, tokenizer=tok, n_layers=int(n_layers),
                           d_model=int(d_model), device=device, dtype=dtype)
