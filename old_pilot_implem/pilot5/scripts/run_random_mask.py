"""
Random-mask control at matched sparsity + content-likelihood eval.
Same structure as Phase 3, with the new scorer.
"""
from __future__ import annotations

from _common import base_parser, load
from src.data import load_pool, make_splits
from src.eval import evaluate
from src.model import load_model_and_tokenizer
from src.random_mask import random_prune
from src.utils import save_json, set_global_seed, result_path


def main():
    parser = base_parser("Random-mask control at matched sparsity.")
    args = parser.parse_args()
    assert args.n is not None, "--n required (used only for bookkeeping)"
    cfg = load(args)
    set_global_seed(args.seed)

    pool = load_pool(args.dataset)
    splits = make_splits(pool, seed=args.seed,
                         eval_test_size=cfg["eval_test_size"],
                         n_values=cfg["n_values"])

    n_runs = int(cfg["random_mask"]["n_runs"])
    raw_sparsity = cfg["random_mask"]["sparsity"]
    sparsity_values = raw_sparsity if isinstance(raw_sparsity, list) else [raw_sparsity]
    multiple = len(sparsity_values) > 1

    for sparsity in sparsity_values:
        sparsity = float(sparsity)
        for run_idx in range(n_runs):
            model, tok = load_model_and_tokenizer(
                cfg["model"]["name"], dtype=cfg["model"]["dtype"],
                trust_remote_code=cfg["model"].get("trust_remote_code", False),
            )
            mask_seed = 10_000 * args.seed + 100 * args.n + run_idx
            diag = random_prune(model, sparsity=sparsity, seed=mask_seed, verbose=True)

            metrics = evaluate(
                model, tok, splits["eval"], dataset=args.dataset,
                device=next(model.parameters()).device.type,
                desc=f"random / {args.dataset} / N={args.n} / seed={args.seed} / "
                     f"sp={sparsity:.2f} / run={run_idx}",
                report_all=bool(cfg.get("eval", {}).get("report_all", True)),
            )
            metrics["method"] = "random_mask"
            metrics["dataset"] = args.dataset
            metrics["seed"] = args.seed
            metrics["N"] = args.n
            metrics["sparsity"] = sparsity
            metrics["mask_seed"] = mask_seed
            metrics["random_mask_diag"] = diag

            extra = f"sp{sparsity:.2f}_run{run_idx}" if multiple else f"run{run_idx}"
            out = result_path(cfg, method="random_mask", dataset=args.dataset,
                              n=args.n, seed=args.seed, extra=extra)
            save_json(metrics, out)
            print(f"[random/{run_idx}] sp={sparsity:.2f}  "
                  f"acc_norm={metrics['acc_norm']:.4f}  "
                  f"sparsity={diag['per_block_sparsity_mean']:.3f}  -> {out}")

            del model
            import gc, torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()