from .statistics import (
    spearman_with_ci,
    partial_spearman,
    bootstrap_spearman,
    shuffled_domain_null,
)
from .decision import apply_decision_rule, DecisionReport
from .plots import (
    plot_R_vs_gap,
    plot_per_layer_R,
    plot_method_losses,
    plot_random_subspace_null,
)

__all__ = [
    "spearman_with_ci",
    "partial_spearman",
    "bootstrap_spearman",
    "shuffled_domain_null",
    "apply_decision_rule",
    "DecisionReport",
    "plot_R_vs_gap",
    "plot_per_layer_R",
    "plot_method_losses",
    "plot_random_subspace_null",
]
