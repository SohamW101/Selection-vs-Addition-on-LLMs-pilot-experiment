"""
Plot 4 — Wanda vs LoRA as function of N
=========================================
For each dataset:
  Two line plots (one figure, side-by-side):
    (a) acc_norm vs N  — one line per method (Wanda Strict, Wanda Unlabeled, LoRA)
    (b) acc_pmi vs N — one line per method

  Wanda lines use a fixed predefined sparsity (WANDA_SPARSITY).
  Scaling is tight to the data range so that crossovers are visible.
 
!! Set WANDA_SPARSITY below (same value as in plot1/plot3) !!

Saved to:
  plots/{dataset}/wanda_vs_lora_vs_N.png

Usage:
    python scripts/analysis/plot4_wanda_vs_lora_vs_N.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _data_utils import (
    DATASETS,
    _plots_dir,
    get_dataset,
    get_method,
    n_values_sorted,
    load_summary,
    baseline_mean,
    mean_with_ci,
)

# ── !! Set the same sparsity you decided on from Plot 1 / Plot 3 !! ──────
WANDA_SPARSITY = {
    "medqa": 0.10,          # e.g. 0.20
    "pubmedqa": 0.10,
    "arc_easy": 0.10,
    "arc_challenge": 0.20,  # e.g. 0.15
}
# ─────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
})

COLOR_WANDA_STRICT = "#2563EB"
COLOR_WANDA_UNLABELED = "#F59E0B"
COLOR_LORA  = "#16A34A"
COLOR_BL    = "#6B7280"
ALPHA_BL    = 0.55


def _tight_ylim(values_lists: list, pad_frac: float = 0.18):
    """
    Compute tight y-limits with a small pad so crossovers are visible.
    pad_frac: fractional padding on the data range.
    """
    all_vals = [v for lst in values_lists for v in lst if not np.isnan(v)]
    if not all_vals:
        return None, None
    vmin, vmax = min(all_vals), max(all_vals)
    rng = vmax - vmin
    if rng < 1e-6:
        rng = 0.05
    return vmin - pad_frac * rng, vmax + pad_frac * rng


def plot_dataset(df_full: pd.DataFrame, dataset: str) -> None:
    df_ds = get_dataset(df_full, dataset)
    if df_ds.empty:
        return

    ns = n_values_sorted(df_ds[df_ds["method_dir"].isin(["lora", "wanda_strict", "wanda_unlabeled"])])
    if not ns:
        return

    w_sp = WANDA_SPARSITY.get(dataset.lower(), 0.10)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    fig.suptitle(
        f"Wanda (sp={w_sp:.2f}) vs LoRA — {dataset.upper()}",
        fontsize=14, fontweight="bold",
    )

    for ax, metric, title in [
        (axes[0], "acc_norm", "acc_norm (Headline)"),
        (axes[1], "acc_pmi",  "acc_pmi (PMI Score)"),
    ]:
        all_series = []
        
        # Wanda Strict
        w_strict_means = []
        df_w_strict = get_method(df_ds, "wanda_strict")
        df_w_strict = df_w_strict[df_w_strict["sparsity"].round(2) == round(w_sp, 2)]
        for N in ns:
            vals = df_w_strict[df_w_strict["N"] == N][metric].values
            m, _, _ = mean_with_ci(vals)
            w_strict_means.append(m)
            
        ax.plot(ns, w_strict_means, "o-", color=COLOR_WANDA_STRICT, lw=2.2, ms=7,
                label=f"Wanda Strict (sp={w_sp:.2f})", zorder=4)
        all_series.append(w_strict_means)
        
        # Wanda Unlabeled
        w_unl_means = []
        df_w_unl = get_method(df_ds, "wanda_unlabeled")
        df_w_unl = df_w_unl[df_w_unl["sparsity"].round(2) == round(w_sp, 2)]
        for N in ns:
            vals = df_w_unl[df_w_unl["N"] == N][metric].values
            m, _, _ = mean_with_ci(vals)
            w_unl_means.append(m)

        ax.plot(ns, w_unl_means, "^--", color=COLOR_WANDA_UNLABELED, lw=2.2, ms=7,
                label=f"Wanda Unlabeled (sp={w_sp:.2f})", zorder=4)
        all_series.append(w_unl_means)

        # LoRA
        l_means = []
        df_l = get_method(df_ds, "lora")
        for N in ns:
            vals = df_l[df_l["N"] == N][metric].values
            m, _, _ = mean_with_ci(vals)
            l_means.append(m)
            
        ax.plot(ns, l_means, "s-", color=COLOR_LORA, lw=2.2, ms=7,
                label="LoRA", zorder=4)
        all_series.append(l_means)
        
        # Baseline
        bl_val = baseline_mean(df_ds, metric)
        if not np.isnan(bl_val):
            ax.axhline(bl_val, color=COLOR_BL, ls="--", lw=1.4, alpha=ALPHA_BL,
                       label=f"Baseline ({bl_val:.3f})", zorder=2)

        ylo, yhi = _tight_ylim(all_series)
        if ylo is not None:
            ax.set_ylim(ylo, yhi)

        ax.set_xscale("log")
        ax.set_xlabel("N (training examples)")
        ax.set_ylabel(title)
        ax.set_title(title)
        
        valid_ns = [n for n in ns if (not np.isnan(w_strict_means[ns.index(n)]) or 
                                      not np.isnan(w_unl_means[ns.index(n)]) or 
                                      not np.isnan(l_means[ns.index(n)]))]
        if not valid_ns:
            valid_ns = ns
            
        ax.set_xticks(valid_ns)
        ax.set_xticklabels([str(n) for n in valid_ns])
        ax.xaxis.set_tick_params(rotation=30)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4, zorder=0)
        ax.set_axisbelow(True)
        ax.legend(fontsize=10, framealpha=0.8)

    out_dir  = _plots_dir(dataset)
    out_path = out_dir / "wanda_vs_lora_vs_N.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


def main() -> None:
    df = load_summary()
    for ds in DATASETS:
        print(f"\n[{ds}] Generating Wanda vs LoRA plot …")
        plot_dataset(df, ds)
    print("\nDone.")

if __name__ == "__main__":
    main()
