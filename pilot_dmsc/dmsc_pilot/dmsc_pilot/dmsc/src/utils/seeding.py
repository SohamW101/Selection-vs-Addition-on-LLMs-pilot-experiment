"""Global determinism. Called once at the top of every executable script.

Notes on determinism guarantees
--------------------------------
* PyTorch matmul kernels become deterministic only when
  ``CUBLAS_WORKSPACE_CONFIG`` is set BEFORE CUDA is initialized. We therefore
  require :func:`deterministic_setup` to be invoked *before* the model is
  loaded.
* Some HuggingFace dataloader workers re-seed via worker_init_fn; we provide a
  helper for that.
* Full bit-exact reproducibility is not always achievable on GPU (e.g. SDPA
  flash kernels). We trade some throughput for deterministic algorithms.
"""
from __future__ import annotations

import os
import random
from typing import Any

import numpy as np
import torch


def deterministic_setup(cfg: Any | None = None) -> None:
    """Configure environment + PyTorch for deterministic algorithms.

    Pass the ``determinism`` sub-tree of the pilot config; missing keys fall
    back to safe defaults.
    """
    cublas_cfg = ":4096:8"
    cudnn_deterministic = True
    cudnn_benchmark = False
    use_det = True

    if cfg is not None:
        cublas_cfg = cfg.get("cublas_workspace_config", cublas_cfg)
        cudnn_deterministic = cfg.get("cudnn_deterministic", cudnn_deterministic)
        cudnn_benchmark = cfg.get("cudnn_benchmark", cudnn_benchmark)
        use_det = cfg.get("torch_use_deterministic_algorithms", use_det)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", cublas_cfg)
    os.environ.setdefault("PYTHONHASHSEED", "0")

    torch.backends.cudnn.deterministic = bool(cudnn_deterministic)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
    if use_det:
        # warn_only=True so a non-deterministic op surfaces a warning instead of
        # crashing in the middle of a 10-hour run.
        torch.use_deterministic_algorithms(True, warn_only=True)


def set_global_seed(seed: int) -> None:
    """Seed every RNG we know about."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id: int) -> None:
    """DataLoader worker initialiser — re-seed numpy/random per worker."""
    base = torch.utils.data.get_worker_info().seed
    seed = (base + worker_id) % (2**32)
    np.random.seed(seed)
    random.seed(seed)
