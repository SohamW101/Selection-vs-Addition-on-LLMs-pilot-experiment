"""
Collect every result JSON under results/ → summary.csv + summary.txt.

Phase 4 addition: rows now carry all four scoring modes (acc_raw, acc_norm,
acc_pmi, legacy_letter_acc) plus the Wanda calib_mode tag. This lets the
analysis plots compare the headline (acc_norm) against the legacy letter
scorer side-by-side, and split Wanda into the strict vs unlabeled arms.

SEAP addition: SEAP rows carry their own dimensions — score_method
(WIFV/WIFN), sparsity_strategy (uniform/logistic/global), and the
config_tag string that uniquely identifies the inner-sweep config. Use
these to filter when plotting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    out_dir = ROOT / "results"
    rows = []
    for p in sorted(out_dir.rglob("*.json")):
        if p.name in {"summary.csv"}:
            continue
        with open(p, "r") as f:
            d = json.load(f)
        # Wanda diagnostics for calib bookkeeping.
        calib_mode = None
        calib_text = None
        if "wanda_diag" in d:
            calib_mode = d["wanda_diag"].get("calib_mode")
            calib_text = d["wanda_diag"].get("calibration_text")

        # SEAP diagnostics.
        seap_score_method = None
        seap_strategy = None
        seap_x0 = None
        seap_k = None
        seap_lambda_scale = None
        seap_protect_head = None
        seap_protect_tail = None
        seap_param_naive = None
        seap_param_costw = None
        seap_config_tag = None
        if "seap_diag" in d:
            sd = d["seap_diag"]
            seap_score_method = sd.get("score_method")
            seap_strategy = sd.get("sparsity_strategy")
            seap_x0 = sd.get("logistic_x0")
            seap_k = sd.get("logistic_k")
            seap_lambda_scale = sd.get("logistic_lambda_scale")
            seap_protect_head = sd.get("protect_head")
            seap_protect_tail = sd.get("protect_tail")
            seap_param_naive = sd.get("param_naive_sparsity")
            seap_param_costw = sd.get("param_cost_weighted_sparsity")
            calib_mode = sd.get("calib_mode") if calib_mode is None else calib_mode
            calib_text = sd.get("calibration_text") if calib_text is None else calib_text
        if "config_tag" in d:
            seap_config_tag = d.get("config_tag")

        # Method dir from the file path (e.g. wanda_strict / seap).
        method_dir = p.parent.name

        rows.append({
            "method": d.get("method", method_dir),
            "method_dir": method_dir,
            "dataset": d.get("dataset"),
            "N": d.get("N", 0),
            "seed": d.get("seed"),
            "sparsity": d.get("sparsity"),
            "n_examples": d.get("n_examples"),
            # Headline + all scoring modes.
            "accuracy": d.get("accuracy"),         # = acc_norm
            "acc_raw": d.get("acc_raw"),
            "acc_norm": d.get("acc_norm"),
            "acc_pmi": d.get("acc_pmi"),
            "legacy_letter_acc": d.get("legacy_letter_acc"),
            "mean_margin": d.get("mean_margin"),
            "brier": d.get("brier"),
            "ece": d.get("ece"),
            "length_bias_pp": d.get("length_bias_pp_correct_minus_others"),
            "calib_mode": calib_mode,
            "calib_text": calib_text,
            "n_calib_used": d.get("n_calib_used"),
            "achieved_sparsity": (
                d.get("wanda_diag", {}).get("per_block_sparsity_mean")
                if "wanda_diag" in d else
                d.get("seap_diag", {}).get("per_block_sparsity_mean")
                if "seap_diag" in d else
                d.get("random_mask_diag", {}).get("per_block_sparsity_mean")
            ),
            # SEAP-specific columns (NaN for other methods).
            "seap_score_method":   seap_score_method,
            "seap_strategy":       seap_strategy,
            "seap_logistic_x0":    seap_x0,
            "seap_logistic_k":     seap_k,
            "seap_lambda_scale":   seap_lambda_scale,
            "seap_protect_head":   seap_protect_head,
            "seap_protect_tail":   seap_protect_tail,
            "seap_param_naive_sparsity":   seap_param_naive,
            "seap_param_cost_weighted_sparsity": seap_param_costw,
            "config_tag": seap_config_tag,
            "file": str(p.relative_to(ROOT)),
        })

    if not rows:
        print("No result JSONs found under results/. Did the sweep run?")
        sys.exit(0)

    df = pd.DataFrame(rows)
    csv_path = out_dir / "summary.csv"
    df.to_csv(csv_path, index=False)

    # Headline table: acc_norm by (dataset, method_dir, N, sparsity).
    # For SEAP, include the config_tag so the row identifies one inner config.
    group_keys_basic = ["dataset", "method_dir", "N", "sparsity"]
    group_keys_seap  = ["dataset", "method_dir", "N", "sparsity",
                        "seap_score_method", "seap_strategy", "config_tag"]

    df_nonseap = df[df["method_dir"] != "seap"]
    df_seap    = df[df["method_dir"] == "seap"]

    txt_path = out_dir / "summary.txt"
    with open(txt_path, "w") as f:
        f.write("Mean test-slice acc_norm across seeds "
                "(count = #seeds aggregated)\n")
        f.write("=" * 72 + "\n")

        if len(df_nonseap):
            agg = (df_nonseap.groupby(group_keys_basic, dropna=False)
                              ["acc_norm"]
                              .agg(["mean", "std", "count"])
                              .reset_index()
                              .sort_values(["dataset", "N", "method_dir", "sparsity"]))
            f.write(agg.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
            f.write("\n\n")

        if len(df_seap):
            f.write("SEAP breakdown (separate due to its extra dimensions):\n")
            f.write("=" * 72 + "\n")
            agg_seap = (df_seap.groupby(group_keys_seap, dropna=False)
                                ["acc_norm"]
                                .agg(["mean", "std", "count"])
                                .reset_index()
                                .sort_values(["dataset", "N", "sparsity",
                                              "seap_score_method", "seap_strategy"]))
            f.write(agg_seap.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
            f.write("\n\n")

        # Scoring-mode comparison for the same rows.
        f.write("Same table, all four scoring modes (non-SEAP only — too wide for SEAP):\n")
        f.write("=" * 72 + "\n")
        if len(df_nonseap):
            agg_full = (df_nonseap.groupby(group_keys_basic, dropna=False)
                                  [["acc_raw", "acc_norm", "acc_pmi", "legacy_letter_acc"]]
                                  .mean().reset_index()
                                  .sort_values(["dataset", "N", "method_dir", "sparsity"]))
            f.write(agg_full.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
            f.write("\n")

    # Console preview
    if len(df_nonseap):
        agg = (df_nonseap.groupby(group_keys_basic, dropna=False)
                          ["acc_norm"]
                          .agg(["mean", "std", "count"])
                          .reset_index()
                          .sort_values(["dataset", "N", "method_dir", "sparsity"]))
        print(agg.to_string(index=False, float_format=lambda x: f"{x:0.4f}"))
    print(f"\nWrote {csv_path}\nWrote {txt_path}")


if __name__ == "__main__":
    main()
