"""
Plot 3 — Sparsity-artefact control: Wanda (strict) vs random_mask at the same
sparsity. At any sparsity where Wanda > random_mask, the gap is the
"selection" effect over generic noise.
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
            continue

        ns = n_values_sorted(df_ds[df_ds["method_dir"] == "wanda_strict"])
        if not ns:
            continue

        ncols = 3
        nrows = (len(ns) + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                                 squeeze=False)

        baseline_acc = baseline_mean(df_ds, "acc_norm")
        for i, N in enumerate(ns):
            r, c = i // ncols, i % ncols
            ax = axes[r][c]

            for method, color, ls in [("wanda_strict", "tab:blue", "-"),
                                       ("random_mask", "tab:red", "--")]:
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
                ax.plot(sps, means, "-o" if ls == "-" else "--o",
                        color=color, label=method)
                ax.fill_between(sps, lo, hi, color=color, alpha=0.15)

            if not np.isnan(baseline_acc):
                ax.axhline(baseline_acc, color="grey", linestyle=":",
                           label=f"baseline ({baseline_acc:.3f})")
            ax.set_title(f"N = {N}")
            ax.set_xlabel("Sparsity ratio")
            ax.set_ylabel("acc_norm")
            ax.grid(alpha=0.3)
            if i == 0:
                ax.legend(fontsize=8)

        for j in range(len(ns), nrows * ncols):
            axes[j // ncols][j % ncols].set_visible(False)

        fig.suptitle(f"Wanda (strict) vs random_mask — {dataset.upper()}")
        fig.tight_layout()
        out = _plots_dir(dataset) / "wanda_vs_random_mask.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        print(f"[plot3] wrote {out}")


if __name__ == "__main__":
    main()