#!/usr/bin/env python
"""Branch-A, step 1 — cache token-averaged activations of the base corpus and
fit the compatibility metric on them.

Outputs
-------
* ``runs/activations/base/<n_layers>×<d_model>.npy``   (one file per layer)
* ``results/metric_state.json``                        (fitted state — k_l, threshold, ...)

The fitted state is persisted so that ``02_compute_compatibility.py`` can
reuse it without re-running the SVD.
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    args = ap.parse_args()

    cfg = load_pilot_config(args.config)
    deterministic_setup(cfg.determinism)
    set_global_seed(cfg.experiment.seeds[0])

    out_dir = resolve_path(cfg.experiment.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = resolve_path(cfg.experiment.results_dir); results_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("build_basis", log_dir=out_dir / "logs")

    # 1. Load base model + tokenizer
    from src.models import load_base_model_and_tokenizer, extract_activations
    bundle = load_base_model_and_tokenizer(cfg.model)
    logger.info(f"loaded base model ({cfg.model.hf_id}); n_layers={bundle.n_layers} d_model={bundle.d_model}")

    # 2. Load base corpus (streaming Pile validation sample)
    from src.data import load_base_corpus
    base_examples = load_base_corpus(cfg.compatibility.base_corpus, bundle.tokenizer,
                                      seed=cfg.experiment.seeds[0])
    logger.info(f"loaded {len(base_examples)} base-corpus sequences (target: {cfg.compatibility.base_corpus.n_sequences})")

    # 3. Cache token-averaged activations
    cache_root = resolve_path(cfg.compatibility.activation_cache.root) / "base"
    cache_root.mkdir(parents=True, exist_ok=True)
    res = extract_activations(
        bundle=bundle,
        examples=base_examples,
        cache_root=str(cache_root),
        domain_id="__base__",
        batch_size=8,
        dtype=cfg.compatibility.activation_cache.dtype,
    )
    logger.info(f"cached {res.n_sequences} base activations under {cache_root}")

    # 4. Fit the compatibility metric
    from src.compatibility import build_metric
    metric = build_metric(cfg.compatibility.metric)
    base_cache = ActivationCache(cache_root)
    metric.fit(base_cache)
    logger.info(f"fitted metric '{metric.name}' on base cache; k_per_layer = "
                + ", ".join(f"L{li}:{k}" for li, k in metric.state_dict()['k_per_layer'].items()))

    # 5. Persist the fitted state. We serialize:
    #    - the metric's state_dict (JSON-safe summary)
    #    - the per-layer projectors + means as .npz (so 02_ doesn't re-SVD)
    state_path = results_dir / "metric_state.json"
    npz_path = out_dir / "metric_state.npz"
    with open(state_path, "w") as f:
        json.dump(metric.state_dict(), f, indent=2)

    if metric.name == "pca_residual":
        np.savez(
            npz_path,
            **{f"V_{li}": V for li, V in metric._projectors.items()},
            **{f"mean_{li}": m for li, m in metric._means.items()},
            **{f"k_{li}": np.array([k], dtype=np.int64) for li, k in metric._k_per_layer.items()},
        )
        logger.info(f"saved metric state -> {state_path}")
        logger.info(f"saved projectors    -> {npz_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
