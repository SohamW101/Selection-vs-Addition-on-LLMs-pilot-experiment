"""Modular compatibility-metric interface.

The pilot ships one concrete implementation (PCA residual). Future work
(SAE residual, CKA overlap, Jacobian, Fisher overlap, ...) plugs in by
implementing :class:`CompatibilityMetric` and registering itself in
:data:`METRIC_REGISTRY`. No other module depends on PCA specifically.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, Type

from .base import CompatibilityMetric, CompatibilityScore
from .pca_residual import PCAResidualMetric


METRIC_REGISTRY: Dict[str, Type[CompatibilityMetric]] = {
    "pca_residual": PCAResidualMetric,
}


def build_metric(cfg) -> CompatibilityMetric:
    """Instantiate a CompatibilityMetric from the resolved metric sub-config.

    ``cfg`` should look like the contents of ``configs/compatibility/*.yaml``::

        name: pca_residual
        class: src.compatibility.pca_residual.PCAResidualMetric    # optional, registry overrides
        params: { ... }
    """
    name = cfg.name
    if name in METRIC_REGISTRY:
        cls: Type[CompatibilityMetric] = METRIC_REGISTRY[name]
    else:
        # Allow ad-hoc registration via dotted path for forward extensibility.
        dotted = cfg.get("class")
        if dotted is None:
            raise KeyError(
                f"Unknown compatibility metric '{name}'. Either register it in "
                f"src/compatibility/__init__.py::METRIC_REGISTRY or specify a "
                f"dotted `class:` path in the YAML."
            )
        mod_name, cls_name = dotted.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod_name), cls_name)
    params = dict(cfg.get("params", {}))
    return cls(**params)


__all__ = [
    "CompatibilityMetric",
    "CompatibilityScore",
    "PCAResidualMetric",
    "METRIC_REGISTRY",
    "build_metric",
]
