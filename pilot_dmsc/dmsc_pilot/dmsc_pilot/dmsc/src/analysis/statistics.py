"""Statistical primitives for Branch C.

We deliberately stick to SciPy's well-tested implementations of Spearman ρ and
combine them with our own bootstrap / partial-correlation wrappers. Every
function in this module is pure and unit-testable.

Notes
-----
* With only 4 domains, Spearman ρ takes one of a small finite set of values
  (any permutation of {0,1,2,3} → at most 24 distinct ρ values). We therefore
  report bootstrap CIs over **seeds** (resampling the per-(domain, method,
  seed) losses), NOT a "bootstrap over 4 points" (which would be uninformative).
* The shuffled-domain null permutes domain labels of the adaptation gap and
  re-computes ρ; we use the full 4!=24 permutations for an exact null in the
  pilot, then report a two-sided p-value.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import spearmanr


@dataclass
class CorrelationResult:
    rho: float
    p_value: float
    ci_low: float = float("nan")
    ci_high: float = float("nan")
    n: int = 0
    notes: str = ""

    def to_dict(self):
        return {
            "rho": float(self.rho),
            "p_value": float(self.p_value),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "n": int(self.n),
            "notes": self.notes,
        }


def spearman_with_ci(
    x: Sequence[float], y: Sequence[float],
    ci: float = 0.95,
) -> CorrelationResult:
    """Spearman ρ + asymptotic Fisher-z CI.

    For n=4 this CI is wide and *should* be wide; with so few points the right
    inference is "we cannot rule out chance", which is exactly what we want
    the analysis to surface.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n < 3:
        return CorrelationResult(rho=float("nan"), p_value=float("nan"), n=n, notes="n<3")

    rho, p = spearmanr(x, y)
    rho = float(rho)
    p = float(p) if not math.isnan(p) else float("nan")
    # Fisher-z transform
    if n < 4 or abs(rho) >= 1.0:
        return CorrelationResult(rho=rho, p_value=p, n=n, notes="CI requires n>=4 and |rho|<1")
    z = math.atanh(rho)
    se = 1.0 / math.sqrt(n - 3)
    # Two-sided z-quantile for the requested CI
    from scipy.stats import norm
    zcrit = float(norm.ppf(0.5 + ci / 2.0))
    lo, hi = z - zcrit * se, z + zcrit * se
    return CorrelationResult(rho=rho, p_value=p, ci_low=math.tanh(lo), ci_high=math.tanh(hi), n=n,
                              notes="Fisher-z CI (asymptotic; treat as indicative for small n).")


def partial_spearman(
    x: Sequence[float], y: Sequence[float], z: Sequence[float],
) -> CorrelationResult:
    """Partial Spearman ρ between x and y controlling for z.

    Implementation: Spearman ρ between the residuals of x|z and y|z, where the
    residuals are obtained by ranking and least-squares regressing the ranks
    of x (resp. y) on the ranks of z. This is the standard "rank-based partial
    correlation" used in non-parametric texts.
    """
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64); z = np.asarray(z, dtype=np.float64)
    from scipy.stats import rankdata

    rx = rankdata(x); ry = rankdata(y); rz = rankdata(z)
    n = len(x)

    def resid(r_target, r_ctrl):
        # Least-squares fit: r_target = a + b*r_ctrl; return residuals
        b, a = np.polyfit(r_ctrl, r_target, 1)
        return r_target - (a + b * r_ctrl)

    ex = resid(rx, rz)
    ey = resid(ry, rz)
    # Edge case: if either residual vector is (numerically) constant, the
    # original variable is fully explained by the control. The partial
    # correlation is then exactly 0, not undefined.
    if np.std(ex) < 1e-12 or np.std(ey) < 1e-12:
        return CorrelationResult(rho=0.0, p_value=1.0, n=int(n),
                                  notes="partial Spearman: one residual is constant (full explanation by control) -> rho=0 by convention")
    rho, p = spearmanr(ex, ey)
    return CorrelationResult(rho=float(rho), p_value=float(p), n=int(n),
                              notes="partial Spearman via rank-residualisation")


def bootstrap_spearman(
    pairs_per_resample,
    n_resamples: int = 10000,
    ci: float = 0.95,
    rng_seed: int = 12345,
) -> Tuple[float, float, float]:
    """Bootstrap a Spearman ρ.

    ``pairs_per_resample`` is a callable: given an ``np.random.Generator``, it
    returns ``(x_vec, y_vec)`` for one bootstrap replicate. This indirection
    lets us bootstrap *over seeds* (the right level of resampling for our
    n=4-domains pilot) without leaking the resampling logic into this module.

    Returns ``(rho_mean, ci_low, ci_high)``.
    """
    rng = np.random.default_rng(rng_seed)
    rhos = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        x, y = pairs_per_resample(rng)
        if len(x) < 3 or np.allclose(np.std(x), 0) or np.allclose(np.std(y), 0):
            rhos[i] = np.nan
            continue
        r, _ = spearmanr(x, y)
        rhos[i] = r
    rhos = rhos[~np.isnan(rhos)]
    if len(rhos) == 0:
        return float("nan"), float("nan"), float("nan")
    alpha = (1.0 - ci) / 2.0
    lo = float(np.quantile(rhos, alpha))
    hi = float(np.quantile(rhos, 1.0 - alpha))
    return float(np.mean(rhos)), lo, hi


def shuffled_domain_null(
    x: Sequence[float], y: Sequence[float],
) -> Dict:
    """Exact permutation null for Spearman ρ on small n.

    For n ≤ 8 we enumerate all permutations (n! ≤ 40320). Returns the observed
    ρ, the full null distribution, and a two-sided p-value.
    """
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    n = len(x)
    obs, _ = spearmanr(x, y)
    null = []
    for perm in itertools.permutations(range(n)):
        r, _ = spearmanr(x, y[list(perm)])
        if not np.isnan(r):
            null.append(r)
    null = np.array(null)
    p_two_sided = float((np.abs(null) >= abs(obs)).mean())
    return {
        "rho_observed": float(obs),
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
        "null_min": float(null.min()),
        "null_max": float(null.max()),
        "p_two_sided": p_two_sided,
        "n_permutations": int(len(null)),
        "null_distribution": null.tolist(),
    }
