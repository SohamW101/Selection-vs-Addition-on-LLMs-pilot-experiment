#!/usr/bin/env python
"""Branch-B sidecar — compute base-model perplexity on each domain's
validation split (the control variable for the partial Spearman analysis).

We compute base PPL using the **same loss mask** that adapter training uses,
so the control variable is directly comparable across domains.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from src.utils import (
    load_pilot_config, set_global_seed, deterministic_setup,
    get_logger, resolve_path,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    args = ap.parse_args()

    cfg = load_pilot_config(args.config)
    deterministic_setup(cfg.determinism)
    set_global_seed(cfg.experiment.seeds[0])

    out_dir = resolve_path(cfg.experiment.output_dir)
    results_dir = resolve_path(cfg.experiment.results_dir)
    logger = get_logger("eval_base_ppl", log_dir=out_dir / "logs")

    from src.models import load_base_model_and_tokenizer
    bundle = load_base_model_and_tokenizer(cfg.model)

    from src.data import load_domain
    from src.evaluation import compute_base_ppl_on_val

    out = {}
    for dom_cfg in cfg.domains:
        split = load_domain(dom_cfg, bundle.tokenizer, seed=cfg.experiment.seeds[0])
        ce = compute_base_ppl_on_val(bundle.model, split.val,
                                     batch_size=cfg.finetuning.optimization.batch_size,
                                     device=bundle.device)
        out[dom_cfg.id] = {"ce_nats_per_token": float(ce), "ppl": float(math.exp(ce))}
        logger.info(f"base PPL[{dom_cfg.id}] = {out[dom_cfg.id]['ppl']:.3f} (CE {ce:.4f})")

    with open(results_dir / "base_ppl.json", "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"wrote {results_dir/'base_ppl.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
