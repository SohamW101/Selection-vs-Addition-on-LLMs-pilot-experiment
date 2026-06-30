import numpy as np
import pytest

from src.analysis.statistics import (
    spearman_with_ci, partial_spearman, bootstrap_spearman, shuffled_domain_null,
)


def test_perfect_monotone_gives_rho_one():
    x = [1, 2, 3, 4]
    y = [10, 20, 30, 40]
    r = spearman_with_ci(x, y)
    assert r.rho == pytest.approx(1.0)


def test_perfect_anti_monotone_gives_rho_minus_one():
    x = [1, 2, 3, 4]
    y = [40, 30, 20, 10]
    r = spearman_with_ci(x, y)
    assert r.rho == pytest.approx(-1.0)


def test_partial_spearman_zeros_out_via_control():
    # Construct: y is a deterministic function of z; x is also a deterministic
    # function of z. Partialling out z should drop ρ(x,y) toward 0.
    z = np.array([1, 2, 3, 4, 5], dtype=float)
    x = z * 2.0
    y = z * 3.0 + 1.0
    raw = spearman_with_ci(x, y)
    part = partial_spearman(x, y, z)
    assert raw.rho == pytest.approx(1.0)
    assert abs(part.rho) < 1e-8


def test_shuffled_domain_null_p_value_in_unit_interval():
    x = [1.0, 2.0, 3.0, 4.0]
    y = [4.0, 3.0, 1.0, 2.0]
    res = shuffled_domain_null(x, y)
    assert 0.0 <= res["p_two_sided"] <= 1.0
    assert res["n_permutations"] == 24


def test_bootstrap_spearman_zero_for_independent_data():
    rng = np.random.default_rng(7)
    def sampler(rng_):
        x = rng_.standard_normal(20)
        y = rng_.standard_normal(20)
        return x, y
    mean, lo, hi = bootstrap_spearman(sampler, n_resamples=500, ci=0.9, rng_seed=42)
    assert lo < mean < hi
    assert -0.5 < mean < 0.5     # weakly correlated by construction
