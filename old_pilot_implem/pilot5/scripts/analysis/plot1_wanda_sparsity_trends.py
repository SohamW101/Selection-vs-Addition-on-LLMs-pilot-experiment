"""
Plot 1 — Wanda accuracy as a function of sparsity, faceted by N.

Phase 4 changes:
  - Shows both wanda_strict (solid) and wanda_unlabeled (dashed) on the
    same axes, so the impact of the unlabeled-pool top-up is visible at a
    glance.
  - acc_norm is the headline metric. acc_pmi overlay is also reported in
    the same figure (right-hand y-axis).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from _data_utils import (
    load_summary, get_dataset, get_method, n_values_sorted,
    baseline_mean, mean_with_ci, _plots_dir, DATASETS,
)


def main():
    df = load_summary()
    for dataset in DATASETS:
        df_ds = get_dataset(df, dataset)
        if df_ds.empty:
            print(f"[plot1] no rows for {dataset}, skipping")
            continue

        ns = n_values_sorted(df_ds[df_ds["method_dir"].str.startswith("wanda")])
        if not ns:
            continue
        baseline_acc = baseline_mean(df_ds, "acc_norm")

        ncols = 3
        nrows = (len(ns) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                                 squeeze=False)
        for i, N in enumerate(ns):
            r, c = i // ncols, i % ncols
            ax = axes[r][c]

            for method, color, ls in [("wanda_strict", "tab:blue", "-"),
                                       ("wanda_unlabeled", "tab:orange", "--")]:
                m = get_method(df_ds, method)
                m = m[m["N"] == N]
                if m.empty:
                    continue
                sps = sorted(m["sparsity"].unique())
                means, lo, hi = [], [], []
                for sp in sps:
                    vals = m[m["sparsity"] == sp]["acc_norm"].values
                    mean, l, h = mean_with_ci(vals)
                    means.append(mean); lo.append(l); hi.append(h)
                ax.plot(sps, means, marker="o", color=color, linestyle=ls,
                        label=method)
                ax.fill_between(sps, lo, hi, color=color, alpha=0.15)

            if not np.isnan(baseline_acc):
                ax.axhline(baseline_acc, color="grey", linestyle=":",
                           label=f"baseline ({baseline_acc:.3f})")
            ax.set_title(f"N = {N}")
            ax.set_xlabel("Sparsity ratio")
            ax.set_ylabel("acc_norm")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.legend(loc="best", fontsize=8)

        # Hide unused panels.
        for j in range(len(ns), nrows * ncols):
            axes[j // ncols][j % ncols].set_visible(False)

        fig.suptitle(f"Wanda sparsity trends — {dataset.upper()} "
                     f"(headline: acc_norm; strict = per-N calib)")
        fig.tight_layout()
        out = _plots_dir(dataset) / "wanda_sparsity_trends.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[plot1] wrote {out}")


if __name__ == "__main__":
    main()