"""
LoRA fine-tune (content-target, see src/lora_train.py) + content-likelihood
eval.
"""
from __future__ import annotations

import tempfile

from _common import base_parser, load
from src.data import load_pool, make_splits
from src.eval import evaluate
from src.lora_train import train_lora
from src.model import load_model_and_tokenizer
from src.utils import save_json, set_global_seed, result_path


def main():
    parser = base_parser("LoRA fine-tune on N in-domain examples.")
    args = parser.parse_args()
    assert args.n is not None, "--n required for LoRA runs"
    cfg = load(args)
    set_global_seed(args.seed)

    pool = load_pool(args.dataset)
    splits = make_splits(pool, seed=args.seed,
                         eval_test_size=cfg["eval_test_size"],
                         n_values=cfg["n_values"])
    train_n = splits[f"train_N{args.n}"]

    dev_size = min(64, max(16, args.n // 4))
    dev = splits["train_unlabeled_pool"][-dev_size:]

    model, tok = load_model_and_tokenizer(
        cfg["model"]["name"], dtype=cfg["model"]["dtype"],
        trust_remote_code=cfg["model"].get("trust_remote_code", False),
    )

    lora_cfg = dict(cfg["lora"])
    lora_cfg["max_seq_len"] = cfg["train_max_seq_len"]

    n_options = int(cfg["datasets"][args.dataset]["n_options"])
    with tempfile.TemporaryDirectory(
        prefix=f"lora-{args.dataset}-N{args.n}-s{args.seed}-"
    ) as tmp:
        model = train_lora(
            model, tok,
            train_examples=train_n,
            eval_examples=dev,
            dataset_name=args.dataset,
            lora_cfg=lora_cfg,
            output_dir=tmp,
            seed=args.seed,
            n_options=n_options,
        )

    metrics = evaluate(
        model, tok, splits["eval"], dataset=args.dataset,
        device=next(model.parameters()).device.type,
        desc=f"lora / {args.dataset} / N={args.n} / seed={args.seed}",
        report_all=bool(cfg.get("eval", {}).get("report_all", True)),
    )
    metrics["method"] = "lora"
    metrics["dataset"] = args.dataset
    metrics["seed"] = args.seed
    metrics["N"] = args.n
    metrics["lora_cfg"] = {
        "r": cfg["lora"]["r"],
        "alpha": cfg["lora"]["alpha"],
        "dropout": cfg["lora"]["dropout"],
        "target_modules": cfg["lora"]["target_modules"],
        "lr": cfg["lora"]["learning_rate"],
        "epochs": cfg["lora"]["num_train_epochs"],
        "training_target": "option_text",
    }

    out = result_path(cfg, method="lora", dataset=args.dataset,
                      n=args.n, seed=args.seed)
    save_json(metrics, out)
    print(f"[lora] acc_norm={metrics['acc_norm']:.4f}  "
          f"acc_pmi={metrics['acc_pmi']:.4f}  "
          f"legacy_letter={metrics['legacy_letter_acc']:.4f}  -> {out}")


if __name__ == "__main__":
    main()