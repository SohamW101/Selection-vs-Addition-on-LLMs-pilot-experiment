"""
SEAP (Sparse Expert Activation Pruning) runner — content-likelihood eval.

This mirrors the structure of ``scripts/run_wanda.py`` so the orchestrator,
aggregator and analysis scripts handle SEAP results the same way they
handle Wanda results.

Per-cell sweep
--------------
For each (dataset, N, seed) triple supplied by the orchestrator, this
script sweeps the full SEAP hyperparameter grid declared in
``configs/default.yaml`` under the ``seap:`` block:

    seap.sparsity            list of target sparsities      e.g. [0.10, 0.20, ...]
    seap.score_method        list of {"WIFV", "WIFN"}
    seap.sparsity_strategy   list of {"uniform", "logistic", "global"}
    seap.logistic_x0         list of floats
    seap.logistic_k          list of floats
    seap.logistic_lambda_scale  list of {None, float}  ("None" → auto-rescale)
    seap.protect_head        int
    seap.protect_tail        int
    seap.head_cost_weighting bool
    seap.calib_mode          {"strict", "unlabeled"}     (same semantics as Wanda)
    seap.calibration_text    {"question_only", "full_prompt"}

Any of these can be a list — the cartesian product is run, one fresh
model load per configuration (since SEAP, like Wanda, mutates the model
in place). Setting a single scalar / non-list value runs that single
configuration. The default config picks a sensible mid-grid; just
override what you want.

The result for each config is saved to
    results/<dataset>/seap/N{n}_seed{seed}_<tag>.json
where <tag> is a deterministic ID built from the active hyperparameters
(so you can drop new sweep dimensions later without colliding with old
files). See ``_config_tag`` below.

CLI overrides
-------------
You can also override the inner sweep from the command line for quick
smoke tests:

    python scripts/run_seap.py --dataset medqa --seed 11 --n 100 \
        --sparsities 0.20 --score-methods WIFV --strategies logistic \
        --calib-mode strict

If a CLI flag is provided, it *replaces* the corresponding config list.
This is the same pattern Wanda's --calib-mode uses.
"""
from __future__ import annotations

import argparse
import gc
import itertools
from typing import Any, Dict, List, Optional, Sequence

import torch

from _common import base_parser, load
from src.data import load_pool, make_splits, load_unlabeled_pool
from src.eval import evaluate
from src.model import load_model_and_tokenizer
from src.seap import seap_prune
from src.utils import save_json, set_global_seed, result_path


# ---------------------------------------------------------------------------
# Calibration set construction — same logic as Wanda's run_wanda.py so the
# Wanda-vs-SEAP comparison is apples-to-apples on the calibration side.
# ---------------------------------------------------------------------------

def _build_calib(args, cfg, splits, calib_mode: str) -> List:
    calib_min = int(cfg["seap"].get("calib_min", cfg["wanda"].get("calib_min", 16)))
    calib_target = int(cfg["seap"].get("calib_target", cfg["wanda"].get("calib_target", 256)))
    train_n = list(splits[f"train_N{args.n}"])

    if calib_mode == "strict":
        if len(train_n) >= calib_min:
            return list(train_n)
        need = calib_min - len(train_n)
        ext_pool = load_unlabeled_pool(args.dataset)
        if ext_pool:
            pad = ext_pool[:need]
        else:
            pad = splits["train_unlabeled_pool"][args.n : args.n + need]
        return list(train_n) + list(pad)

    if calib_mode == "unlabeled":
        if len(train_n) >= calib_target:
            return list(train_n[:calib_target])
        need = calib_target - len(train_n)
        ext_pool = load_unlabeled_pool(args.dataset)
        if ext_pool:
            pad = ext_pool[:need]
        else:
            pad = splits["train_unlabeled_pool"][args.n : args.n + need]
        return list(train_n) + list(pad)

    raise ValueError(f"unknown calib_mode {calib_mode!r}")


# ---------------------------------------------------------------------------
# Sweep helpers — turn each "knob" in the config into a list, then
# cartesian-product them. CLI args (if supplied) override config lists.
# ---------------------------------------------------------------------------

def _as_list(v, name) -> List:
    if v is None:
        return [None]
    if isinstance(v, (list, tuple)):
        return list(v)
    return [v]


def _build_sweep_grid(cfg: Dict, cli_overrides: Dict[str, Optional[List]]
                      ) -> List[Dict[str, Any]]:
    seap = cfg.get("seap", {})
    knobs = {
        "sparsity":             cli_overrides.get("sparsities")    or _as_list(seap.get("sparsity",            [0.20]), "sparsity"),
        "score_method":         cli_overrides.get("score_methods") or _as_list(seap.get("score_method",        ["WIFV"]), "score_method"),
        "sparsity_strategy":    cli_overrides.get("strategies")    or _as_list(seap.get("sparsity_strategy",   ["logistic"]), "sparsity_strategy"),
        "logistic_x0":          _as_list(seap.get("logistic_x0",          [0.3]), "logistic_x0"),
        "logistic_k":           _as_list(seap.get("logistic_k",           [1.0]), "logistic_k"),
        "logistic_lambda_scale":_as_list(seap.get("logistic_lambda_scale",[None]), "logistic_lambda_scale"),
        "calibration_text":     cli_overrides.get("calib_texts")   or _as_list(seap.get("calibration_text",    ["question_only"]), "calibration_text"),
        "calib_mode":           cli_overrides.get("calib_modes")   or _as_list(seap.get("calib_mode",          ["strict"]), "calib_mode"),
    }
    # Non-list scalars (kept fixed across the sweep).
    fixed = {
        "protect_head":         int(seap.get("protect_head", 0)),
        "protect_tail":         int(seap.get("protect_tail", 1)),
        "head_cost_weighting":  bool(seap.get("head_cost_weighting", True)),
    }
    grid = []
    keys = list(knobs.keys())
    for combo in itertools.product(*[knobs[k] for k in keys]):
        item = dict(zip(keys, combo))
        # Skip logistic-only knobs when the strategy isn't logistic — keep
        # only one row per (non-logistic) strategy with logistic_* set to None
        # so the result tag deduplicates and we don't waste compute.
        if item["sparsity_strategy"] != "logistic":
            if (item["logistic_x0"], item["logistic_k"], item["logistic_lambda_scale"]) != \
               (knobs["logistic_x0"][0], knobs["logistic_k"][0], knobs["logistic_lambda_scale"][0]):
                continue
        # Skip global-only knobs (cost weighting) when not global.
        item.update(fixed)
        grid.append(item)

    # Deduplicate by tag.
    seen = set()
    uniq = []
    for item in grid:
        tag = _config_tag(item)
        if tag in seen:
            continue
        seen.add(tag)
        uniq.append(item)
    return uniq


def _config_tag(c: Dict[str, Any]) -> str:
    """Compact, deterministic tag for the result filename. Includes only the
    fields that actually vary the run — so the filename grows monotonically
    as we add knobs."""
    parts = [
        f"sp{float(c['sparsity']):.2f}",
        f"{c['score_method']}",
        f"{c['sparsity_strategy']}",
        f"calib-{c['calib_mode']}",
        f"ct-{c['calibration_text']}",
    ]
    if c["sparsity_strategy"] == "logistic":
        ls = c["logistic_lambda_scale"]
        ls_tag = "auto" if ls is None else f"{float(ls):.2f}"
        parts += [
            f"x0{float(c['logistic_x0']):.2f}",
            f"k{float(c['logistic_k']):.2f}",
            f"L{ls_tag}",
        ]
    if c["sparsity_strategy"] == "global":
        parts.append(f"hcw{int(bool(c['head_cost_weighting']))}")
    if c["protect_head"] or c["protect_tail"] != 1:
        parts.append(f"ph{c['protect_head']}pt{c['protect_tail']}")
    return "_".join(parts)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = base_parser("SEAP structured pruning with content-likelihood eval.")
    parser.add_argument("--sparsities", nargs="+", type=float, default=None,
                        help="Override seap.sparsity (e.g. --sparsities 0.10 0.20 0.30).")
    parser.add_argument("--score-methods", nargs="+",
                        choices=["WIFV", "WIFN"], default=None,
                        help="Override seap.score_method.")
    parser.add_argument("--strategies", nargs="+",
                        choices=["uniform", "logistic", "global"], default=None,
                        help="Override seap.sparsity_strategy.")
    parser.add_argument("--calib-mode", choices=["strict", "unlabeled"],
                        default=None,
                        help="Override seap.calib_mode (run only one mode).")
    parser.add_argument("--calib-text", choices=["question_only", "full_prompt"],
                        default=None,
                        help="Override seap.calibration_text.")
    args = parser.parse_args()
    assert args.n is not None, "--n required for SEAP runs"
    cfg = load(args)
    set_global_seed(args.seed)

    cli_overrides = {
        "sparsities":    args.sparsities,
        "score_methods": args.score_methods,
        "strategies":    args.strategies,
        "calib_modes":   [args.calib_mode] if args.calib_mode is not None else None,
        "calib_texts":   [args.calib_text] if args.calib_text is not None else None,
    }

    pool = load_pool(args.dataset)
    splits = make_splits(pool, seed=args.seed,
                         eval_test_size=cfg["eval_test_size"],
                         n_values=cfg["n_values"])

    grid = _build_sweep_grid(cfg, cli_overrides)
    print(f"[seap] sweep has {len(grid)} configurations.")

    for cfg_idx, knobs in enumerate(grid):
        tag = _config_tag(knobs)
        print("\n" + "=" * 60)
        print(f"[seap] ({cfg_idx+1}/{len(grid)}) {tag}  "
              f"dataset={args.dataset}  N={args.n}  seed={args.seed}")
        print("=" * 60)

        calib = _build_calib(args, cfg, splits, calib_mode=knobs["calib_mode"])

        # Fresh model per config — SEAP mutates the weights in place.
        model, tok = load_model_and_tokenizer(
            cfg["model"]["name"], dtype=cfg["model"]["dtype"],
            trust_remote_code=cfg["model"].get("trust_remote_code", False),
        )

        diag = seap_prune(
            model, tok,
            calib_examples=calib,
            dataset=args.dataset,
            sparsity=float(knobs["sparsity"]),
            score_method=str(knobs["score_method"]),
            sparsity_strategy=str(knobs["sparsity_strategy"]),
            logistic_x0=float(knobs["logistic_x0"]),
            logistic_k=float(knobs["logistic_k"]),
            logistic_lambda_scale=(None if knobs["logistic_lambda_scale"] is None
                                   else float(knobs["logistic_lambda_scale"])),
            protect_head=int(knobs["protect_head"]),
            protect_tail=int(knobs["protect_tail"]),
            head_cost_weighting=bool(knobs["head_cost_weighting"]),
            calibration_text=str(knobs["calibration_text"]),
            calib_mode_label=str(knobs["calib_mode"]),
            max_seq_len=int(cfg["calib_max_seq_len"]),
            device=next(model.parameters()).device.type,
            verbose=True,
        )

        metrics = evaluate(
            model, tok, splits["eval"], dataset=args.dataset,
            device=next(model.parameters()).device.type,
            desc=f"seap / {args.dataset} / N={args.n} / seed={args.seed} / {tag}",
            report_all=bool(cfg.get("eval", {}).get("report_all", True)),
        )
        metrics["method"] = "seap"
        metrics["dataset"] = args.dataset
        metrics["seed"] = args.seed
        metrics["N"] = args.n
        metrics["sparsity"] = float(knobs["sparsity"])
        metrics["score_method"] = knobs["score_method"]
        metrics["sparsity_strategy"] = knobs["sparsity_strategy"]
        metrics["calib_mode"] = knobs["calib_mode"]
        metrics["calibration_text"] = knobs["calibration_text"]
        metrics["n_calib_used"] = len(calib)
        metrics["seap_diag"] = diag
        metrics["config_tag"] = tag

        out = result_path(cfg, method="seap", dataset=args.dataset,
                          n=args.n, seed=args.seed, extra=tag)
        save_json(metrics, out)
        print(f"[seap/{tag}] acc_norm={metrics['acc_norm']:.4f}  "
              f"acc_pmi={metrics['acc_pmi']:.4f}  "
              f"sparsity(cost)={diag['param_cost_weighted_sparsity']:.3f}  "
              f"-> {out}")

        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
