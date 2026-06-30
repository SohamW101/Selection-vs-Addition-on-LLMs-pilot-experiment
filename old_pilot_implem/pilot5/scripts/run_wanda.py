"""
Wanda-style domain-conditioned pruning + content-likelihood eval.

PHASE 4 CHANGE: per-N calibration. The Phase 3 script always padded calibration
to a fixed 256 prompts regardless of N, which (because of nested deterministic
splits) made the calibration set identical for every N. Phase 4 implements
two modes side-by-side:

  calib_mode = "strict"    (default headline arm)
      calib = train_N{n}     # exactly N labeled prompts (or N + minimal pad)
      Below a small floor (calib_min = 16) we pad from train_unlabeled_pool
      so the per-column L2 estimates aren't degenerate. This floor lives at
      ~5% of the smallest non-trivial N and never dominates the calibration.

  calib_mode = "unlabeled" (parallel ablation arm)
      calib = train_N{n} + train_unlabeled_pool[n : calib_target]
      The Phase 3 behaviour, kept so we can quantify the asymmetric-data
      advantage Wanda gets when *unlabeled* in-domain text is available.

When the dataset has a separate large unlabeled pool (e.g. PubMedQA PQA-U),
the unlabeled arm pulls from that pool instead of the labeled rest.

Both modes are run by the orchestrator on the same (dataset, N, seed, sparsity)
grid; results are routed to results/<dataset>/wanda_strict/... vs
results/<dataset>/wanda_unlabeled/...

Usage:
    python scripts/run_wanda.py --dataset medqa --seed 11 --n 100
        --calib-mode strict    (default; override with --calib-mode unlabeled)
"""
from __future__ import annotations

import argparse

from _common import base_parser, load
from src.data import load_pool, make_splits, load_unlabeled_pool
from src.eval import evaluate
from src.model import load_model_and_tokenizer
from src.utils import save_json, set_global_seed, result_path
from src.wanda import wanda_prune


def main():
    parser = base_parser("Wanda pruning with per-N calibration.")
    parser.add_argument("--calib-mode", choices=["strict", "unlabeled"],
                        default=None,
                        help="Override config wanda.calib_mode.")
    args = parser.parse_args()
    assert args.n is not None, "--n required for Wanda runs"
    cfg = load(args)
    set_global_seed(args.seed)

    pool = load_pool(args.dataset)
    splits = make_splits(pool, seed=args.seed,
                         eval_test_size=cfg["eval_test_size"],
                         n_values=cfg["n_values"])

    calib_mode = args.calib_mode or str(cfg["wanda"].get("calib_mode", "strict"))
    calib_min    = int(cfg["wanda"].get("calib_min", 16))
    calib_target = int(cfg["wanda"].get("calib_target", 256))

    train_n = list(splits[f"train_N{args.n}"])

    if calib_mode == "strict":
        if len(train_n) >= calib_min:
            calib = list(train_n)
        else:
            # Pad the floor with a small slice of the unlabeled pool — only
            # enough to reach calib_min. This pad is small (≤ calib_min - N)
            # and is never large enough to wash out the per-N variation.
            need = calib_min - len(train_n)
            ext_pool = load_unlabeled_pool(args.dataset)
            if ext_pool:
                pad = ext_pool[:need]
            else:
                pad = splits["train_unlabeled_pool"][args.n : args.n + need]
            calib = list(train_n) + list(pad)
    elif calib_mode == "unlabeled":
        # The Phase 3 behaviour: top up to calib_target.
        if len(train_n) >= calib_target:
            calib = list(train_n[:calib_target])
        else:
            need = calib_target - len(train_n)
            ext_pool = load_unlabeled_pool(args.dataset)
            if ext_pool:
                pad = ext_pool[:need]
            else:
                pad = splits["train_unlabeled_pool"][args.n : args.n + need]
            calib = list(train_n) + list(pad)
    else:
        raise ValueError(f"unknown calib_mode {calib_mode}")

    raw_sparsity = cfg["wanda"]["sparsity"]
    sparsity_values = raw_sparsity if isinstance(raw_sparsity, list) else [raw_sparsity]
    multiple = len(sparsity_values) > 1

    method_dir = "wanda_strict" if calib_mode == "strict" else "wanda_unlabeled"

    for sparsity in sparsity_values:
        sparsity = float(sparsity)
        if multiple:
            print(f"\n{'='*60}")
            print(f"[wanda/{calib_mode}] sparsity={sparsity:.2f}  "
                  f"dataset={args.dataset}  N={args.n}  seed={args.seed}  "
                  f"|calib|={len(calib)}")
            print(f"{'='*60}")

        # Pruning is in-place — load a fresh copy of the model per run.
        model, tok = load_model_and_tokenizer(
            cfg["model"]["name"], dtype=cfg["model"]["dtype"],
            trust_remote_code=cfg["model"].get("trust_remote_code", False),
        )

        calibration_text = str(cfg["wanda"].get("calibration_text", "question_only"))
        diag = wanda_prune(
            model, tok,
            calib_examples=calib,
            dataset=args.dataset,
            sparsity=sparsity,
            max_seq_len=int(cfg["calib_max_seq_len"]),
            device=next(model.parameters()).device.type,
            verbose=True,
            calibration_text=calibration_text,
            calib_mode_label=calib_mode,
        )

        metrics = evaluate(
            model, tok, splits["eval"], dataset=args.dataset,
            device=next(model.parameters()).device.type,
            desc=f"wanda-{calib_mode} / {args.dataset} / N={args.n} / "
                 f"seed={args.seed} / sp={sparsity:.2f}",
            report_all=bool(cfg.get("eval", {}).get("report_all", True)),
        )
        metrics["method"] = method_dir
        metrics["dataset"] = args.dataset
        metrics["seed"] = args.seed
        metrics["N"] = args.n
        metrics["sparsity"] = sparsity
        metrics["n_calib_used"] = len(calib)
        metrics["wanda_diag"] = diag

        extra = f"sp{sparsity:.2f}" if multiple else ""
        out = result_path(cfg, method=method_dir, dataset=args.dataset,
                          n=args.n, seed=args.seed, extra=extra)
        save_json(metrics, out)
        print(f"[wanda/{calib_mode}] sp={sparsity:.2f}  "
              f"acc_norm={metrics['acc_norm']:.4f}  "
              f"acc_pmi={metrics['acc_pmi']:.4f}  "
              f"sparsity={diag['per_block_sparsity_mean']:.3f}  -> {out}")

        del model
        import gc, torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()