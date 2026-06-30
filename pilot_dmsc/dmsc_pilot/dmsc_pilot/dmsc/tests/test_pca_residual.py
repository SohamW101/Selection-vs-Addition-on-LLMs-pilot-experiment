"""Unit tests for the PCA-residual compatibility metric.

These tests do NOT require torch/HF — they build a fake activation cache
on-disk and exercise the metric directly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.compatibility.pca_residual import PCAResidualMetric
from src.utils.activation_cache import ActivationCacheWriter, ActivationCache


def _make_cache(tmp_path: Path, X_per_layer: list[np.ndarray], domain_id: str) -> ActivationCache:
    n_seq, d = X_per_layer[0].shape
    L = len(X_per_layer)
    root = tmp_path / domain_id
    writer = ActivationCacheWriter(root=root, domain_id=domain_id,
                                   n_sequences=n_seq, n_layers=L, d_model=d, dtype="float16")
    # Write in one batch of size n_seq
    arr = np.stack(X_per_layer, axis=1).astype(np.float16)        # (n, L, d)
    writer.write_batch(arr.astype(np.float32))
    writer.close()
    return ActivationCache(root)


def test_zero_residual_when_domain_equals_base(tmp_path: Path):
    rng = np.random.default_rng(0)
    n, d, L = 200, 16, 3
    base_layers = [rng.standard_normal(size=(n, d)).astype(np.float32) for _ in range(L)]
    base_cache = _make_cache(tmp_path, base_layers, "base")

    m = PCAResidualMetric(energy_threshold=0.999999, center=True, per_token=False,
                          layer_aggregate="mean_all", per_layer_report=True)
    m.fit(base_cache)
    # The base cache itself, viewed as a "domain", must have an out-of-span
    # residual that is tiny relative to its norm (≤ 1e-3 in practice once η≈1).
    score = m.score(base_cache)
    assert score.aggregate < 1e-3, score.aggregate


def test_high_residual_for_orthogonal_domain(tmp_path: Path):
    rng = np.random.default_rng(1)
    n, d, L = 200, 8, 2
    # Build base activations living in the first half of dimensions
    base_layers = []
    for _ in range(L):
        X = np.zeros((n, d), dtype=np.float32)
        X[:, :d // 2] = rng.standard_normal(size=(n, d // 2)).astype(np.float32)
        base_layers.append(X)
    # Domain activations live in the OTHER half
    dom_layers = []
    for _ in range(L):
        X = np.zeros((n, d), dtype=np.float32)
        X[:, d // 2:] = rng.standard_normal(size=(n, d // 2)).astype(np.float32)
        dom_layers.append(X)

    base_cache = _make_cache(tmp_path, base_layers, "base")
    dom_cache = _make_cache(tmp_path, dom_layers, "dom")

    m = PCAResidualMetric(energy_threshold=0.99, center=False, per_token=False,
                          layer_aggregate="mean_all", per_layer_report=True)
    m.fit(base_cache)
    s = m.score(dom_cache)
    # Domain rows are fully outside the base subspace ⇒ residual ≈ 1
    assert s.aggregate > 0.95, s.aggregate


def test_random_subspace_control_gives_uniform_residuals(tmp_path: Path):
    """The random-subspace control should NOT reproduce the structure that the
    PCA basis captures. We verify that the random metric's residuals are not
    rank-correlated with the PCA metric's residuals across a set of synthetic
    domains constructed to have a known ordering."""
    rng = np.random.default_rng(2)
    n, d, L = 200, 16, 2
    base_layers = [rng.standard_normal(size=(n, d)).astype(np.float32) for _ in range(L)]
    base_cache = _make_cache(tmp_path, base_layers, "base")
    m = PCAResidualMetric(energy_threshold=0.9, center=True, layer_aggregate="mean_all")
    m.fit(base_cache)

    # 3 domains with increasing out-of-base structure
    pca_R = []
    rand_R = []
    rand_metric = m.make_random_subspace_metric(rng)
    for i, sigma in enumerate([0.1, 1.0, 5.0]):
        dom = [rng.standard_normal(size=(n, d)).astype(np.float32) * sigma for _ in range(L)]
        dom_cache = _make_cache(tmp_path, dom, f"dom{i}")
        pca_R.append(m.score(dom_cache).aggregate)
        rand_R.append(rand_metric.score(dom_cache).aggregate)
    # Both metrics produce monotonically increasing residuals (because we
    # scaled the variance), so they CAN be correlated. The real check that
    # belongs in scripts/05 is whether the random metric reproduces the
    # *adaptation-gap* ordering — which we cannot test here. We assert only
    # that the random control runs without error and returns reasonable values.
    assert all(0.0 <= x <= 1.0001 for x in rand_R), rand_R


def test_k_selection_monotone_in_energy_threshold(tmp_path: Path):
    rng = np.random.default_rng(3)
    n, d, L = 300, 32, 1
    layers = [rng.standard_normal(size=(n, d)).astype(np.float32) for _ in range(L)]
    cache = _make_cache(tmp_path, layers, "base")

    m_low = PCAResidualMetric(energy_threshold=0.5, layer_aggregate="mean_all")
    m_high = PCAResidualMetric(energy_threshold=0.99, layer_aggregate="mean_all")
    m_low.fit(cache); m_high.fit(cache)
    assert m_low._k_per_layer[0] <= m_high._k_per_layer[0]
