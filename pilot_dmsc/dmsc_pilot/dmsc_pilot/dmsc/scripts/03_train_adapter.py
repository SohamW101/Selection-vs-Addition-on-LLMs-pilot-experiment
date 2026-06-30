#!/usr/bin/env python
"""Branch-B — train ONE (domain, method, seed, lr) combination.

This script is intentionally a *single* atomic unit so it can be invoked in
parallel (across GPUs or runs) and so that failure of one cell does not
contaminate others. The orchestration wrapper that fans out across all
(domain × method × seed × lr) combinations is ``scripts/run_pilot.sh``.

Output: one JSON per run under ``results/runs/<domain>__<method>__s<seed>__lr<lr>.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.utils import (
    load_pilot_config, set_global_seed, deterministic_setup,
    get_logger, resolve_path,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--domain", required=True, help="domain id (e.g. news)")
    ap.add_argument("--method", required=True, help="method name (e.g. lora_r4)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    args = ap.parse_args()

    cfg = load_pilot_config(args.config)
    deterministic_setup(cfg.determinism)
    set_global_seed(args.seed)

    out_dir = resolve_path(cfg.experiment.output_dir)
    results_dir = resolve_path(cfg.experiment.results_dir)
    runs_dir = results_dir / "runs"; runs_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    logger = get_logger(f"train.{args.domain}.{args.method}.s{args.seed}.lr{args.lr}", log_dir=log_dir)

    # Resolve method + domain sub-configs
    dom_cfg = next(d for d in cfg.domains if d.id == args.domain)
    method_cfg = next(m for m in cfg.finetuning.methods if m.name == args.method)

    # Load base model + adapter
    from src.models import load_base_model_and_tokenizer
    bundle = load_base_model_and_tokenizer(cfg.model)
    # Re-enable grad on the (yet-to-be-defined) adapter params; the base
    # weights stay frozen because we have not flipped requires_grad on them.
    from src.finetuning import build_adapter_model, train_one_run
    model, adapter_info = build_adapter_model(bundle.model, method_cfg)
    logger.info(f"adapter: {adapter_info.to_dict()}")

    # Load the domain (deterministic seed = args.seed so train shuffling differs across seeds)
    from src.data import load_domain
    split = load_domain(dom_cfg, bundle.tokenizer, seed=args.seed)
    logger.info(f"domain {args.domain}: n_train={len(split.train)} n_val={len(split.val)} "
                f"n_train_unique={split.n_train_unique}")

    result = train_one_run(
        model=model,
        tokenizer=bundle.tokenizer,
        train_examples=split.train,
        val_examples=split.val,
        optim_cfg=cfg.finetuning.optimization,
        device=bundle.device,
        domain_id=args.domain,
        method_name=args.method,
        seed=args.seed,
        lr=args.lr,
        log_dir=log_dir,
    )

    out_path = runs_dir / f"{args.domain}__{args.method}__s{args.seed}__lr{args.lr:g}.json"
    with open(out_path, "w") as f:
        json.dump(result.to_dict(), f, indent=2)
    logger.info(f"wrote {out_path} (final val_loss={result.final_val_loss:.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
