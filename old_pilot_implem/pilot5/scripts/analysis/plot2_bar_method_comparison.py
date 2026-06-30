"""
Plot 2 — Headline method comparison: baseline vs Wanda (best sparsity) vs
LoRA, across N. acc_norm vs N (left) and acc_pmi vs N (right).

Phase 4 difference vs Phase 3 plot2: shows the headline content-scoring
result (acc_norm + acc_pmi), with the legacy letter scorer plotted as a
faint grey line on the same axes so the "letter-mode vs content-mode" gap
is visible at a glance.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from _data_utils import (
    load_summary, get_dataset, get_method, n_values_sorted,
    baseline_mean, mean_with_ci, _plots_dir, DATASETS,
)


def best_wanda_at_N(df_ds, method, N, metric="acc_norm"):
    """Return (sparsity, mean, lo, hi) for the best-acc wanda config at N."""
    m = get_method(df_ds, method)
    m = m[m["N"] == N]
    if m.empty:
        return None
    # For each sparsity, compute the seed-mean of acc_norm; pick the best.
    sps = sorted(m["sparsity"].unique())
    rows = []
    for sp in sps:
        vals = m[m["sparsity"] == sp][metric].values
        mean, lo, hi = mean_with_ci(vals)
        rows.append((sp, mean, lo, hi))
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows[0]


def main():
    df = load_summary()
    for dataset in DATASETS:
        df_ds = get_dataset(df, dataset)
        if df_ds.empty:
            continue

        ns = n_values_sorted(df_ds[df_ds["method_dir"].isin(
            ["lora", "wanda_strict", "wanda_unlabeled"])])
        if not ns:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for ax, metric, title in [
            (axes[0], "acc_norm", "Content score (acc_norm) — HEADLINE"),
            (axes[1], "acc_pmi",  "PMI score (acc_pmi) — Holtzman 2021"),
        ]:
            # LoRA curve.
            lora_means, lora_lo, lora_hi = [], [], []
            for N in ns:
                vals = df_ds[(df_ds["method_dir"] == "lora") &
                             (df_ds["N"] == N)][metric].values
                m, lo, hi = mean_with_ci(vals)
                lora_means.append(m); lora_lo.append(lo); lora_hi.append(hi)
            ax.plot(ns, lora_means, "-s", color="tab:green", label="LoRA")
            ax.fill_between(ns, lora_lo, lora_hi, color="tab:green", alpha=0.15)

            # Wanda (strict, best sparsity per N) curve.
            for method, color, ls in [("wanda_strict", "tab:blue", "-"),
                                       ("wanda_unlabeled", "tab:orange", "--")]:
                means, lo, hi = [], [], []
                for N in ns:
                    best = best_wanda_at_N(df_ds, method, N, metric=metric)
                    if best is None:
                        means.append(np.nan); lo.append(np.nan); hi.append(np.nan)
                    else:
                        _, mm, ll, hh = best
                        means.append(mm); lo.append(ll); hi.append(hh)
                ax.plot(ns, means, "-o", color=color, linestyle=ls,
                        label=f"{method} (best sp)")
                ax.fill_between(ns, lo, hi, color=color, alpha=0.12)

            # Baseline horizontal line.
            bm = baseline_mean(df_ds, metric)
            if not np.isnan(bm):
                ax.axhline(bm, color="grey", linestyle=":",
                           label=f"baseline ({bm:.3f})")

            # Legacy letter scorer for LoRA — faint grey, same axis.
            legacy_lora = []
            for N in ns:
                vals = df_ds[(df_ds["method_dir"] == "lora") &
                             (df_ds["N"] == N)]["legacy_letter_acc"].values
                m, _, _ = mean_with_ci(vals)
                legacy_lora.append(m)
            ax.plot(ns, legacy_lora, "--", color="lightgrey",
                    label="LoRA (legacy letter)")

            ax.set_xscale("log")
            ax.set_xlabel("N (training examples)")
            ax.set_ylabel(metric)
            ax.set_title(title)
            ax.grid(alpha=0.3)
            ax.legend(loc="best", fontsize=8)

        fig.suptitle(f"Headline method comparison — {dataset.upper()}")
        fig.tight_layout()
        out = _plots_dir(dataset) / "method_comparison_vs_N.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[plot2] wrote {out}")


if __name__ == "__main__":
    main()