"""Abstract base class for compatibility metrics.

A metric is fit ONCE on the pretrained activation distribution (Branch A
basis), then scored against any number of domain activation caches. The
interface is intentionally narrow so that alternative metrics (CKA,
Jacobian, SAE residual, ...) can be dropped in with minimal effort.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any

from ..utils.activation_cache import ActivationCache


@dataclass
class CompatibilityScore:
    domain_id: str
    aggregate: float                                # single scalar — main predictor
    per_layer: Dict[int, float] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)   # metric-specific diagnostics

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "aggregate": float(self.aggregate),
            "per_layer": {int(k): float(v) for k, v in self.per_layer.items()},
            "extras": self.extras,
        }


class CompatibilityMetric(ABC):
    """A compatibility metric R(model, domain). Fit on base, score on domain."""

    name: str = "abstract"

    @abstractmethod
    def fit(self, base_cache: ActivationCache) -> None:
        """Fit the metric using the pretrained activation cache.

        Implementations must be deterministic given a fixed cache and a fixed
        seed (if applicable).
        """

    @abstractmethod
    def score(self, domain_cache: ActivationCache) -> CompatibilityScore:
        """Score a domain activation cache against the fitted base.

        Must return a :class:`CompatibilityScore` whose ``aggregate`` field is
        the single scalar consumed by the analysis pipeline.
        """

    def state_dict(self) -> Dict[str, Any]:
        """Optional: return a serializable summary for caching / audit. The base
        class returns an empty dict; subclasses should override to expose the
        actual fitted state (basis sizes, centring, etc.)."""
        return {"name": self.name}
