#!/usr/bin/env python
"""Branch-0: dataset / leakage audit.

Loads every domain configured in ``configs/pilot.yaml`` and runs the audit
checks in ``src/data/validation.py``. Writes one ``results/audit_<domain>.json``
per domain plus a combined ``results/audit_summary.json`` and exits non-zero
if any ERROR-level finding is present.

This script never touches GPU and never trains anything. It is safe to run
locally on CPU as a pre-flight check before launching the full pilot.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.utils import load_pilot_config, set_global_seed, get_logger, resolve_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    ap.add_argument("--out", default="results")
    ap.add_argument("--strict", action="store_true",
                    help="Exit non-zero on WARNING as well as ERROR.")
    args = ap.parse_args()

    cfg = load_pilot_config(args.config)
    out_dir = resolve_path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("audit", log_dir=out_dir / "logs")
    set_global_seed(cfg.experiment.seeds[0])

    from transformers import AutoTokenizer
    from src.data import load_domain, audit_domain

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.tokenizer.hf_id,
        revision=cfg.model.tokenizer.get("revision", "main"),
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    summary = {"domains": {}, "all_clear": True}
    any_error = False
    any_warning = False

    for dom_cfg in cfg.domains:
        logger.info(f"--- auditing domain '{dom_cfg.id}' ---")
        split = load_domain(dom_cfg, tokenizer, seed=cfg.experiment.seeds[0])
        rep = audit_domain(split, tokenizer=tokenizer)
        rep_dict = rep.to_dict()
        rep_dict["counts"] = {
            "n_train": len(split.train),
            "n_train_unique": split.n_train_unique,
            "n_val": len(split.val),
            "seq_len": split.seq_len,
        }
        rep_dict["notes"] = split.notes
        with open(out_dir / f"audit_{dom_cfg.id}.json", "w") as f:
            json.dump(rep_dict, f, indent=2)
        summary["domains"][dom_cfg.id] = {
            "has_errors": rep.has_errors,
            "n_findings": len(rep.findings),
        }
        for f in rep.findings:
            line = f"[{f.level}] {f.check}: {f.message}"
            if f.level == "ERROR":
                any_error = True; logger.error(line)
            elif f.level == "WARNING":
                any_warning = True; logger.warning(line)
            else:
                logger.info(line)

    summary["all_clear"] = not any_error
    with open(out_dir / "audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"summary written to {out_dir/'audit_summary.json'}")

    if any_error or (args.strict and any_warning):
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
