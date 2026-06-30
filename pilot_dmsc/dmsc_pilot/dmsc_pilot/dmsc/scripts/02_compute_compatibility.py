#!/usr/bin/env python
"""Branch-A, step 2 — compute R(model, D) for every configured domain.

Loads the metric state saved by ``01_build_basis.py``, extracts token-averaged
activations on each domain's *training* split (≤ 5000 sequences in the pilot;
we deliberately use the training split because the goal is to predict
adaptation behaviour, and adaptation is a function of the training data
distribution), and writes one ``results/R_<domain>.json`` plus a combined
``results/compatibility_scores.json``.

This script MUST NOT touch any fine-tuning state. It is read-only with
respect to the trained adapters.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.utils import (
    load_pilot_config, set_global_seed, deterministic_setup,
    get_logger, resolve_path, ActivationCache,
)


def _restore_pca_metric(cfg_metric, npz_path: Path, state_json: dict):
    """Reload PCAResidualMetric state from disk."""
    from src.compatibility.pca_residual import PCAResidualMetric
    npz = np.load(npz_path)
    m = PCAResidualMetric(**dict(cfg_metric.params))
    m._d_model = int(state_json["d_model"])
    m._n_layers = int(state_json["n_layers"])
    for li in range(m._n_layers):
        m._projectors[li] = npz[f"V_{li}"]
        m._means[li] = npz[f"mean_{li}"]
        m._k_per_layer[li] = int(npz[f"k_{li}"][0])
    m._fitted = True
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    args = ap.parse_args()

    cfg = load_pilot_config(args.config)
    deterministic_setup(cfg.determinism)
    set_global_seed(cfg.experiment.seeds[0])

    out_dir = resolve_path(cfg.experiment.output_dir)
    results_dir = resolve_path(cfg.experiment.results_dir)
    logger = get_logger("compatibility", log_dir=out_dir / "logs")

    # Load metric state from Branch-A step 1
    from src.compatibility import build_metric
    state_json_path = results_dir / "metric_state.json"
    npz_path = out_dir / "metric_state.npz"
    if not state_json_path.exists() or not npz_path.exists():
        logger.error("metric state not found — run scripts/01_build_basis.py first.")
        return 2
    with open(state_json_path) as f:
        state_json = json.load(f)
    metric = _restore_pca_metric(cfg.compatibility.metric, npz_path, state_json)

    # Load base model (we only need the tokenizer + forward pass; weights stay frozen)
    from src.models import load_base_model_and_tokenizer, extract_activations
    bundle = load_base_model_and_tokenizer(cfg.model)

    from src.data import load_domain
    scores = {}
    for dom_cfg in cfg.domains:
        logger.info(f"--- domain {dom_cfg.id} ---")
        split = load_domain(dom_cfg, bundle.tokenizer, seed=cfg.experiment.seeds[0])
        # Use the TRAINING split (Branch A predicts adaptation behaviour, which
        # is a function of the training distribution). Cap at the configured n.
        domain_examples = split.train[: int(dom_cfg.n_train_sequences)]
        cache_root = resolve_path(cfg.compatibility.activation_cache.root) / dom_cfg.id
        extract_activations(
            bundle=bundle,
            examples=domain_examples,
            cache_root=str(cache_root),
            domain_id=dom_cfg.id,
            batch_size=8,
            dtype=cfg.compatibility.activation_cache.dtype,
        )
        cache = ActivationCache(cache_root)
        score = metric.score(cache)
        with open(results_dir / f"R_{dom_cfg.id}.json", "w") as f:
            json.dump(score.to_dict(), f, indent=2)
        scores[dom_cfg.id] = score.to_dict()
        logger.info(f"R[{dom_cfg.id}] = {score.aggregate:.6f}")

    with open(results_dir / "compatibility_scores.json", "w") as f:
        json.dump({"metric": metric.name, "scores": scores}, f, indent=2)
    logger.info(f"wrote {results_dir/'compatibility_scores.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
