"""PCA-residual compatibility metric — the first concrete instantiation.

Mathematical statement
----------------------
For layer ``l``, let ``X_base^l ∈ R^{n × d}`` be token-averaged base-distribution
activations (one row per sequence), optionally mean-centred. Let

    X_base^l = U Σ V^T          (thin SVD, columns of V orthonormal)

and pick ``k_l`` as the smallest integer such that the cumulative energy
``Σ_{i≤k} σ_i² / Σ_i σ_i² ≥ η`` (default η = 0.99). Define the projector

    P_l = V_{:k} V_{:k}^T ∈ R^{d × d}.

For a domain activation matrix ``X_D^l`` (token-averaged), the *out-of-span
residual* is

    R_D^l = ‖X_D^l − X_D^l P_l‖_F² / ‖X_D^l‖_F²    ∈ [0, 1].

Reasoning is that:
* The rows of ``V_{:k}`` are right singular vectors and span the principal row
  subspace; ``X P`` projects each row onto that subspace.
* If centring is enabled, the same mean is subtracted from domain activations
  before the projection (so the residual measures *additional* offset beyond
  the base mean shift, not the base mean shift itself).

Aggregation
-----------
``layer_aggregate`` controls how per-layer ``R_l`` values are reduced to a
single scalar:
* ``mean_all``      — arithmetic mean over all layers
* ``mean_mid_late`` — mean over layers ``[L/2, L-1]`` (default; matches the
  proposal's prediction that early layers carry universal features while
  domain-specific structure concentrates mid-to-late).
* ``max``           — maximum per-layer R
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .base import CompatibilityMetric, CompatibilityScore
from ..utils.activation_cache import ActivationCache


class PCAResidualMetric(CompatibilityMetric):
    name = "pca_residual"

    def __init__(
        self,
        energy_threshold: float = 0.99,
        center: bool = True,
        per_token: bool = False,
        layer_aggregate: str = "mean_mid_late",
        per_layer_report: bool = True,
    ) -> None:
        if not (0 < energy_threshold <= 1):
            raise ValueError("energy_threshold must be in (0, 1].")
        if layer_aggregate not in {"mean_all", "mean_mid_late", "max"}:
            raise ValueError(f"layer_aggregate={layer_aggregate} not supported.")
        if per_token:
            raise NotImplementedError(
                "per_token=True is a planned ablation; the pilot uses token-averaged "
                "activations and the activation cache stores only those."
            )
        self.energy_threshold = float(energy_threshold)
        self.center = bool(center)
        self.per_token = bool(per_token)
        self.layer_aggregate = layer_aggregate
        self.per_layer_report = bool(per_layer_report)

        # Fitted state — populated by .fit()
        self._fitted = False
        self._means: Dict[int, np.ndarray] = {}                 # layer -> (d,)
        self._projectors: Dict[int, np.ndarray] = {}            # layer -> (d, k) with orthonormal cols
        self._k_per_layer: Dict[int, int] = {}
        self._d_model: int | None = None
        self._n_layers: int | None = None

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _pick_k(singular_values: np.ndarray, energy_threshold: float) -> int:
        s2 = singular_values.astype(np.float64) ** 2
        total = s2.sum()
        if total <= 0:
            return 1
        cum = np.cumsum(s2) / total
        k = int(np.searchsorted(cum, energy_threshold) + 1)
        return max(1, min(k, len(singular_values)))

    # ---------------------------------------------------------------- fit
    def fit(self, base_cache: ActivationCache) -> None:
        d = base_cache.d_model
        L = base_cache.n_layers
        self._d_model = d
        self._n_layers = L
        self._means.clear()
        self._projectors.clear()
        self._k_per_layer.clear()

        for li, arr in base_cache.iter_layers():
            # arr: (n, d) in float16 — promote to float32 for stable SVD
            X = arr.astype(np.float32, copy=False)
            if self.center:
                mu = X.mean(axis=0)
                Xc = X - mu
            else:
                mu = np.zeros(d, dtype=np.float32)
                Xc = X
            # Economy SVD; only need the right singular vectors V (and singular
            # values to choose k).
            #   X_c = U Σ V^T
            # numpy returns Vt of shape (min(n,d), d).
            _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            k = self._pick_k(S, self.energy_threshold)
            Vk = Vt[:k, :].T.astype(np.float32, copy=False)     # (d, k), orthonormal columns
            self._means[li] = mu.astype(np.float32, copy=False)
            self._projectors[li] = Vk
            self._k_per_layer[li] = int(k)

        self._fitted = True

    # ---------------------------------------------------------------- score
    def _R_layer(self, layer_idx: int, X: np.ndarray) -> float:
        """Compute R_D^l for one layer given the fitted basis."""
        mu = self._means[layer_idx]
        Vk = self._projectors[layer_idx]                    # (d, k)
        Xc = X.astype(np.float32, copy=False) - mu          # (n, d)
        # Projected rows: (Xc @ Vk) @ Vk.T  → (n, d).
        Xp = (Xc @ Vk) @ Vk.T
        resid = Xc - Xp
        num = float(np.linalg.norm(resid) ** 2)
        denom = float(np.linalg.norm(Xc) ** 2)
        if denom == 0.0:
            return 0.0
        return num / denom

    def _aggregate(self, per_layer: Dict[int, float]) -> float:
        keys = sorted(per_layer.keys())
        vals = np.array([per_layer[k] for k in keys], dtype=np.float64)
        if self.layer_aggregate == "mean_all":
            return float(vals.mean())
        if self.layer_aggregate == "max":
            return float(vals.max())
        # mean_mid_late: indices >= floor(L/2)
        cutoff = len(keys) // 2
        return float(vals[cutoff:].mean()) if len(vals[cutoff:]) > 0 else float(vals.mean())

    def score(self, domain_cache: ActivationCache) -> CompatibilityScore:
        if not self._fitted:
            raise RuntimeError("PCAResidualMetric.score() called before .fit().")
        if domain_cache.d_model != self._d_model:
            raise RuntimeError(
                f"d_model mismatch: base {self._d_model} vs domain {domain_cache.d_model}"
            )
        if domain_cache.n_layers != self._n_layers:
            raise RuntimeError(
                f"n_layers mismatch: base {self._n_layers} vs domain {domain_cache.n_layers}"
            )

        per_layer: Dict[int, float] = {}
        for li, arr in domain_cache.iter_layers():
            per_layer[li] = self._R_layer(li, arr)

        agg = self._aggregate(per_layer)
        return CompatibilityScore(
            domain_id=domain_cache.domain_id,
            aggregate=agg,
            per_layer=per_layer if self.per_layer_report else {},
            extras={
                "k_per_layer": dict(self._k_per_layer),
                "energy_threshold": self.energy_threshold,
                "centered": self.center,
                "layer_aggregate": self.layer_aggregate,
            },
        )

    # ---------------------------------------------------------------- aux
    def state_dict(self) -> Dict:
        return {
            "name": self.name,
            "energy_threshold": self.energy_threshold,
            "center": self.center,
            "layer_aggregate": self.layer_aggregate,
            "fitted": self._fitted,
            "k_per_layer": dict(self._k_per_layer),
            "d_model": self._d_model,
            "n_layers": self._n_layers,
        }

    # ---------------------------------------------------------------- controls
    def make_random_subspace_metric(self, rng: np.random.Generator) -> "PCAResidualMetric":
        """Return a *new* metric whose projectors are random orthonormal
        ``k_l``-dim subspaces of R^d (same ``k_l`` as this metric per layer).

        Used by ``05_analyze.py`` for the random-subspace control.
        """
        if not self._fitted:
            raise RuntimeError("Cannot build random control before fitting.")
        ctrl = PCAResidualMetric(
            energy_threshold=self.energy_threshold,
            center=self.center,
            per_token=self.per_token,
            layer_aggregate=self.layer_aggregate,
            per_layer_report=self.per_layer_report,
        )
        ctrl._d_model = self._d_model
        ctrl._n_layers = self._n_layers
        for li, k in self._k_per_layer.items():
            # Sample a random d×k matrix and orthonormalise via QR.
            A = rng.standard_normal(size=(self._d_model, k)).astype(np.float32)
            Q, _ = np.linalg.qr(A)
            ctrl._projectors[li] = Q[:, :k]
            ctrl._means[li] = self._means[li].copy()           # keep centring identical
            ctrl._k_per_layer[li] = k
        ctrl._fitted = True
        return ctrl
