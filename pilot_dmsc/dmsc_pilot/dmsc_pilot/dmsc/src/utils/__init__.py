"""Utility re-exports.

We import torch-dependent symbols lazily so that NumPy-only unit tests
(activation cache, PCA-residual, statistics) can run on hosts without a CUDA
PyTorch install.
"""
from .config import load_pilot_config, load_yaml, resolve_path
from .logging_utils import get_logger
from .activation_cache import ActivationCache, ActivationCacheWriter


def set_global_seed(seed: int) -> None:
    """Forwarded to :func:`src.utils.seeding.set_global_seed` lazily."""
    from .seeding import set_global_seed as _impl
    _impl(seed)


def deterministic_setup(cfg=None) -> None:
    """Forwarded to :func:`src.utils.seeding.deterministic_setup` lazily."""
    from .seeding import deterministic_setup as _impl
    _impl(cfg)


__all__ = [
    "load_pilot_config",
    "load_yaml",
    "resolve_path",
    "set_global_seed",
    "deterministic_setup",
    "get_logger",
    "ActivationCache",
    "ActivationCacheWriter",
]
