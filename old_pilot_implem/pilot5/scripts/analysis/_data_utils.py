"""
Shared data loader for the Phase 4 analysis plots.

Differences vs Phase 3:
  - Aggregates across ALL seeds (not just seed 11).
  - Returns mean ± bootstrap CI when more than one seed is present.
  - Knows about wanda_strict vs wanda_unlabeled vs random_mask vs lora.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SUMMARY_CSV = ROOT / "results" / "summary.csv"
PLOTS_ROOT = ROOT / "plots"


DATASETS = ["medqa", "pubmedqa", "arc_easy"]
ALL_METHODS = ["baseline", "wanda_strict", "wanda_unlabeled",
               "random_mask", "lora"]


def _plots_dir(dataset: str) -> Path:
    p = PLOTS_ROOT / dataset
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY_CSV)
    # Sparsity is sometimes saved as float, sometimes NaN. Round to 2 dp.
    df["sparsity"] = df["sparsity"].round(2)
    return df


def get_dataset(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    return df[df["dataset"].str.lower() == dataset.lower()].copy()


def get_method(df_ds: pd.DataFrame, method: str) -> pd.DataFrame:
    return df_ds[df_ds["method_dir"] == method].copy()


def n_values_sorted(df: pd.DataFrame) -> list[int]:
    return sorted(int(v) for v in df["N"].unique() if int(v) != 0)


def baseline_mean(df_ds: pd.DataFrame, metric: str = "acc_norm") -> float:
    bl = df_ds[df_ds["method_dir"] == "baseline"]
    if bl.empty:
        return float("nan")
    return float(bl[metric].mean())


def mean_with_ci(values: np.ndarray, n_boot: int = 2000,
                 ci: float = 0.95) -> tuple[float, float, float]:
    """Return (mean, lo, hi) bootstrap CI on the seed-mean."""
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    if values.size == 0:
        return (float("nan"), float("nan"), float("nan"))
    if values.size == 1:
        return (float(values[0]), float(values[0]), float(values[0]))
    rng = np.random.default_rng(0)
    boots = rng.choice(values, size=(n_boot, values.size), replace=True).mean(axis=1)
    lo = float(np.quantile(boots, (1 - ci) / 2))
    hi = float(np.quantile(boots, 1 - (1 - ci) / 2))
    return (float(values.mean()), lo, hi)
