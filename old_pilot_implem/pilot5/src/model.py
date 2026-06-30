"""
Model + tokenizer loading. One place, one function — easy to swap.

We always load the *base* Llama-3.1-8B in bf16 (no quantization) on a single
GPU. The 36 GB VRAM budget is comfortable for the weights (~16 GB) plus the
working memory needed by Wanda calibration / LoRA training.
"""
from __future__ import annotations

from typing import Tuple, Optional

import os
hf_token = os.getenv("HF_TOKEN")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def load_model_and_tokenizer(
    model_name: str,
    dtype: str = "bfloat16",
    device: Optional[str] = None,
    trust_remote_code: bool = False,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Returns (model, tokenizer). Model is on `device` (default: 'cuda' if available).
    Pad token is set to EOS (Llama base has no pad token), which is the standard
    convention for causal-LM scoring/training.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    torch_dtype = _DTYPE_MAP[dtype]
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=trust_remote_code, use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        token=hf_token,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    # Avoid KV-cache during calibration / multi-pass scoring — saves memory
    # and prevents subtle issues when the same layer is hooked twice.
    model.config.use_cache = False
    return model, tokenizer
