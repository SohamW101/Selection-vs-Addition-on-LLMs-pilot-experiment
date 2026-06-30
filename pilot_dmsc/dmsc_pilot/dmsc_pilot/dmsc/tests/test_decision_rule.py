from omegaconf import OmegaConf

from src.analysis.decision import apply_decision_rule


_RULE = OmegaConf.create({
    "proceed_if": {"spearman_min": 0.8, "partial_spearman_min": 0.5, "random_subspace_max": 0.2},
    "kill_if":    {"spearman_max": 0.4, "partial_spearman_near_zero_abs": 0.1},
})


def test_proceed_decision():
    r = apply_decision_rule(spearman=0.9, partial_spearman=0.7, random_subspace_rho=0.1, rule_cfg=_RULE)
    assert r.decision == "PROCEED"


def test_kill_low_rho():
    r = apply_decision_rule(spearman=0.3, partial_spearman=0.6, random_subspace_rho=0.1, rule_cfg=_RULE)
    assert r.decision == "KILL"


def test_kill_random_competitive():
    r = apply_decision_rule(spearman=0.85, partial_spearman=0.7, random_subspace_rho=0.85, rule_cfg=_RULE)
    assert r.decision == "KILL"


def test_kill_partial_near_zero():
    r = apply_decision_rule(spearman=0.85, partial_spearman=0.05, random_subspace_rho=0.1, rule_cfg=_RULE)
    assert r.decision == "KILL"


def test_inconclusive():
    r = apply_decision_rule(spearman=0.7, partial_spearman=0.4, random_subspace_rho=0.15, rule_cfg=_RULE)
    assert r.decision == "INCONCLUSIVE"
