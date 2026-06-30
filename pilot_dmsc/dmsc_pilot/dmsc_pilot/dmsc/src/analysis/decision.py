"""Pre-registered PROCEED / INCONCLUSIVE / KILL decision rule.

This module is the *only* place where the kill/proceed thresholds are evaluated.
The thresholds themselves live in ``configs/pilot.yaml`` under
``analysis.decision_rule`` so they are versioned and visible.

Decision logic (from pilot plan §2.7):
* PROCEED iff
    spearman >= proceed_if.spearman_min
    AND partial_spearman >= proceed_if.partial_spearman_min
    AND random_subspace_rho <= proceed_if.random_subspace_max
* KILL iff
    spearman <= kill_if.spearman_max
    OR random_subspace_rho is competitive with the observed ρ
    OR |partial_spearman| <= kill_if.partial_spearman_near_zero_abs
       (i.e. PPL alone explains the relationship)
* Otherwise INCONCLUSIVE.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class DecisionReport:
    decision: str                                       # "PROCEED" | "INCONCLUSIVE" | "KILL"
    reasons: List[str] = field(default_factory=list)
    inputs: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"decision": self.decision, "reasons": self.reasons, "inputs": self.inputs}


def apply_decision_rule(
    *,
    spearman: float,
    partial_spearman: float,
    random_subspace_rho: float,
    rule_cfg,
) -> DecisionReport:
    proceed = rule_cfg.proceed_if
    kill = rule_cfg.kill_if

    inputs = {
        "spearman": float(spearman),
        "partial_spearman": float(partial_spearman),
        "random_subspace_rho": float(random_subspace_rho),
        "thresholds": {
            "proceed_if.spearman_min": float(proceed.spearman_min),
            "proceed_if.partial_spearman_min": float(proceed.partial_spearman_min),
            "proceed_if.random_subspace_max": float(proceed.random_subspace_max),
            "kill_if.spearman_max": float(kill.spearman_max),
            "kill_if.partial_spearman_near_zero_abs": float(kill.partial_spearman_near_zero_abs),
        },
    }

    reasons: List[str] = []

    # ---------------- KILL checks ----------------
    kill_hit = False
    if not (spearman == spearman) or spearman <= kill.spearman_max:                # NaN-safe
        kill_hit = True
        reasons.append(f"Spearman ρ={spearman:.3f} ≤ kill threshold {kill.spearman_max}.")
    if random_subspace_rho >= abs(spearman) * 0.9 and random_subspace_rho > proceed.random_subspace_max:
        kill_hit = True
        reasons.append(
            f"Random-subspace ρ={random_subspace_rho:.3f} is competitive with the observed "
            f"ρ={spearman:.3f}; predictor is not specific to the pretrained basis."
        )
    if abs(partial_spearman) <= kill.partial_spearman_near_zero_abs:
        kill_hit = True
        reasons.append(
            f"Partial Spearman controlling for base PPL is ~0 (|{partial_spearman:.3f}| ≤ "
            f"{kill.partial_spearman_near_zero_abs}); the predictor adds no information over PPL."
        )
    if kill_hit:
        return DecisionReport(decision="KILL", reasons=reasons, inputs=inputs)

    # ---------------- PROCEED checks ----------------
    if (
        spearman >= proceed.spearman_min
        and partial_spearman >= proceed.partial_spearman_min
        and random_subspace_rho <= proceed.random_subspace_max
    ):
        reasons.append(f"All PROCEED gates passed: ρ={spearman:.3f}, partial-ρ={partial_spearman:.3f}, random ρ={random_subspace_rho:.3f}.")
        return DecisionReport(decision="PROCEED", reasons=reasons, inputs=inputs)

    # ---------------- INCONCLUSIVE ----------------
    if spearman < proceed.spearman_min:
        reasons.append(f"ρ={spearman:.3f} below PROCEED threshold {proceed.spearman_min}.")
    if partial_spearman < proceed.partial_spearman_min:
        reasons.append(f"partial-ρ={partial_spearman:.3f} below PROCEED threshold {proceed.partial_spearman_min}.")
    if random_subspace_rho > proceed.random_subspace_max:
        reasons.append(f"random-subspace ρ={random_subspace_rho:.3f} above PROCEED ceiling {proceed.random_subspace_max}.")
    if not reasons:
        reasons.append("Did not match either PROCEED or KILL criteria.")
    return DecisionReport(decision="INCONCLUSIVE", reasons=reasons, inputs=inputs)
