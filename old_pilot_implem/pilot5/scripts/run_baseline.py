"""
Zero-shot baseline evaluation. Same as Phase 3 except the scorer is now
content-likelihood (see src/eval.py).
"""
from __future__ import annotations

from _common import base_parser, load
from src.data import load_pool, make_splits
from src.eval import evaluate
from src.model import load_model_and_tokenizer
from src.utils import save_json, set_global_seed, result_path


def main():
    parser = base_parser("Zero-shot baseline evaluation.")
    args = parser.parse_args()
    cfg = load(args)
    set_global_seed(args.seed)

    pool = load_pool(args.dataset)
    splits = make_splits(pool, seed=args.seed,
                         eval_test_size=cfg["eval_test_size"],
                         n_values=cfg["n_values"])

    model, tok = load_model_and_tokenizer(
        cfg["model"]["name"], dtype=cfg["model"]["dtype"],
        trust_remote_code=cfg["model"].get("trust_remote_code", False),
    )

    metrics = evaluate(model, tok, splits["eval"], dataset=args.dataset,
                       device=next(model.parameters()).device.type,
                       desc=f"baseline / {args.dataset} / seed={args.seed}",
                       report_all=bool(cfg.get("eval", {}).get("report_all", True)))
    metrics["method"] = "baseline"
    metrics["dataset"] = args.dataset
    metrics["seed"] = args.seed
    metrics["N"] = 0

    out = result_path(cfg, method="baseline", dataset=args.dataset,
                      n=0, seed=args.seed)
    save_json(metrics, out)
    print(f"[baseline] acc_norm={metrics['acc_norm']:.4f}  "
          f"acc_pmi={metrics['acc_pmi']:.4f}  "
          f"legacy_letter={metrics['legacy_letter_acc']:.4f}  -> {out}")


if __name__ == "__main__":
    main()
