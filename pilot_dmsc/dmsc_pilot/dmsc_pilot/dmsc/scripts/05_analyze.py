#!/usr/bin/env python
"""Branch-C — aggregate Branch A + Branch B outputs and produce the final
analysis: Spearman ρ, partial Spearman, random-subspace + shuffled-domain
controls, bootstrap CIs over seeds, and the pre-registered decision report.

This is the *only* place where R and ΔL are combined. The two branches must
have already finished:

* ``results/compatibility_scores.json``   (Branch A)
* ``results/runs/*.json``                  (Branch B)
* ``results/base_ppl.json``                (Branch B side-car)

Outputs:

* ``results/aggregated_runs.json``         — per (domain, method, seed): best-LR loss
* ``results/adaptation_gaps.json``         — per domain: ΔL mean + per-seed
* ``results/correlations.json``            — Spearman, partial, shuffled-null
* ``results/random_subspace_control.json`` — null distribution + summary stats
* ``results/pilot_decision.json``          — PROCEED / INCONCLUSIVE / KILL
* plots under ``plots/``
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.utils import load_pilot_config, get_logger, resolve_path, ActivationCache


def _load_runs(runs_dir: Path) -> List[dict]:
    out = []
    for p in sorted(runs_dir.glob("*.json")):
        with open(p) as f:
            out.append(json.load(f))
    return out


def _best_lr_per_seed(runs: List[dict]) -> Dict[Tuple[str, str, int], dict]:
    """For each (domain, method, seed) keep only the LR with the lowest
    final_val_loss. This implements the LR-sweep-MIN fairness rule."""
    grouped = defaultdict(list)
    for r in runs:
        grouped[(r["domain_id"], r["method"], r["seed"])].append(r)
    out = {}
    for key, lst in grouped.items():
        out[key] = min(lst, key=lambda r: r["final_val_loss"])
    return out


def _compute_gaps(best_runs: Dict[Tuple[str, str, int], dict],
                  domains: List[str], seeds: List[int]) -> Dict[str, dict]:
    """ΔL(D) = mean_seed( L_IA3(D) − min_r L_LoRA-r(D) )."""
    lora_methods = ["lora_r4", "lora_r16", "lora_r64"]
    out = {}
    for d in domains:
        per_seed = []
        for s in seeds:
            ia3_key = (d, "ia3", s)
            if ia3_key not in best_runs:
                raise KeyError(f"missing run: {ia3_key}")
            l_ia3 = best_runs[ia3_key]["final_val_loss"]
            l_lora = min(best_runs[(d, m, s)]["final_val_loss"] for m in lora_methods
                          if (d, m, s) in best_runs)
            per_seed.append(l_ia3 - l_lora)
        out[d] = {
            "per_seed_gap": [float(x) for x in per_seed],
            "mean_gap": float(np.mean(per_seed)),
            "std_gap": float(np.std(per_seed)),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.yaml")
    args = ap.parse_args()

    cfg = load_pilot_config(args.config)
    results_dir = resolve_path(cfg.experiment.results_dir)
    plots_dir = resolve_path(cfg.experiment.plots_dir); plots_dir.mkdir(parents=True, exist_ok=True)
    logger = get_logger("analyze", log_dir=resolve_path(cfg.experiment.output_dir) / "logs")

    # ---- 1. Load Branch A: R per domain ----
    with open(results_dir / "compatibility_scores.json") as f:
        compat = json.load(f)
    R_by_domain = {d: v["aggregate"] for d, v in compat["scores"].items()}
    per_layer_by_domain = {d: {int(k): v for k, v in dct["per_layer"].items()} for d, dct in compat["scores"].items()}
    logger.info(f"R: {R_by_domain}")

    # ---- 2. Load Branch B: best LR per (domain, method, seed) ----
    runs_dir = results_dir / "runs"
    if not runs_dir.exists():
        logger.error(f"{runs_dir} missing — run scripts/03_train_adapter.py first.")
        return 2
    runs = _load_runs(runs_dir)
    best = _best_lr_per_seed(runs)
    domains = list(R_by_domain.keys())
    seeds = list(cfg.experiment.seeds)
    gaps = _compute_gaps(best, domains, seeds)
    with open(results_dir / "adaptation_gaps.json", "w") as f:
        json.dump(gaps, f, indent=2)

    # Per (domain, method) raw losses for the bar chart
    losses_by_domain_method: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for (d, m, s), r in best.items():
        losses_by_domain_method[d][m].append(r["final_val_loss"])

    # ---- 3. Load Branch B side-car: base PPL ----
    with open(results_dir / "base_ppl.json") as f:
        base_ppl = json.load(f)
    ppl_by_domain = {d: base_ppl[d]["ppl"] for d in domains}

    # ---- 4. Build the (R, ΔL) vector across domains ----
    R_vec = np.array([R_by_domain[d] for d in domains])
    gap_vec = np.array([gaps[d]["mean_gap"] for d in domains])
    ppl_vec = np.array([ppl_by_domain[d] for d in domains])

    from src.analysis import (
        spearman_with_ci, partial_spearman, bootstrap_spearman,
        shuffled_domain_null, apply_decision_rule,
        plot_R_vs_gap, plot_per_layer_R, plot_method_losses, plot_random_subspace_null,
    )

    spear = spearman_with_ci(R_vec, gap_vec)
    partial = partial_spearman(R_vec, gap_vec, ppl_vec)
    perm_null = shuffled_domain_null(R_vec, gap_vec)

    # Bootstrap over seeds: re-sample one seed per (domain, method), recompute the gap, recompute ρ
    def resampler(rng: np.random.Generator):
        gap_resampled = []
        for d in domains:
            s = int(rng.choice(seeds))
            ia3 = best[(d, "ia3", s)]["final_val_loss"]
            lora = min(best[(d, m, s)]["final_val_loss"] for m in ("lora_r4", "lora_r16", "lora_r64") if (d, m, s) in best)
            gap_resampled.append(ia3 - lora)
        return R_vec, np.array(gap_resampled)

    boot_mean, boot_lo, boot_hi = bootstrap_spearman(
        resampler,
        n_resamples=int(cfg.analysis.bootstrap.n_resamples),
        ci=float(cfg.analysis.bootstrap.ci),
        rng_seed=int(cfg.analysis.bootstrap.rng_seed),
    )

    # ---- 5. Random-subspace control ----
    random_ctrl = {"per_trial_rho": [], "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    if cfg.analysis.controls.random_subspace.enabled:
        # Rebuild the metric (load fitted state), then sample N random-subspace twins
        from src.compatibility.pca_residual import PCAResidualMetric
        npz_path = resolve_path(cfg.experiment.output_dir) / "metric_state.npz"
        state_json_path = results_dir / "metric_state.json"
        if npz_path.exists() and state_json_path.exists():
            with open(state_json_path) as f:
                state_json = json.load(f)
            npz = np.load(npz_path)
            metric = PCAResidualMetric(**dict(cfg.compatibility.metric.params))
            metric._d_model = int(state_json["d_model"])
            metric._n_layers = int(state_json["n_layers"])
            for li in range(metric._n_layers):
                metric._projectors[li] = npz[f"V_{li}"]
                metric._means[li] = npz[f"mean_{li}"]
                metric._k_per_layer[li] = int(npz[f"k_{li}"][0])
            metric._fitted = True

            n_trials = int(cfg.analysis.controls.random_subspace.n_trials)
            rng = np.random.default_rng(54321)
            rhos = []
            for t in range(n_trials):
                ctrl = metric.make_random_subspace_metric(rng)
                R_rand = []
                for d in domains:
                    cache = ActivationCache(resolve_path(cfg.compatibility.activation_cache.root) / d)
                    R_rand.append(ctrl.score(cache).aggregate)
                r = spearman_with_ci(R_rand, gap_vec).rho
                rhos.append(r)
                logger.info(f"random-subspace trial {t}: ρ={r:+.3f}")
            random_ctrl = {
                "per_trial_rho": [float(x) for x in rhos],
                "mean": float(np.mean(rhos)),
                "ci_low": float(np.quantile(rhos, 0.025)),
                "ci_high": float(np.quantile(rhos, 0.975)),
            }
            with open(results_dir / "random_subspace_control.json", "w") as f:
                json.dump(random_ctrl, f, indent=2)
        else:
            logger.warning("metric state files not found; skipping random-subspace control.")

    # ---- 6. Decision ----
    decision = apply_decision_rule(
        spearman=spear.rho,
        partial_spearman=partial.rho,
        random_subspace_rho=float(np.nanmax(np.abs(random_ctrl["per_trial_rho"]))) if random_ctrl["per_trial_rho"] else 0.0,
        rule_cfg=cfg.analysis.decision_rule,
    )

    # ---- 7. Write everything ----
    correlations = {
        "domains": domains,
        "R": R_vec.tolist(),
        "adaptation_gap": gap_vec.tolist(),
        "base_ppl": ppl_vec.tolist(),
        "spearman": spear.to_dict(),
        "partial_spearman_controlling_ppl": partial.to_dict(),
        "bootstrap_spearman_over_seeds": {
            "mean": float(boot_mean), "ci_low": float(boot_lo), "ci_high": float(boot_hi),
        },
        "shuffled_domain_null": perm_null,
    }
    with open(results_dir / "correlations.json", "w") as f:
        json.dump(correlations, f, indent=2)
    with open(results_dir / "pilot_decision.json", "w") as f:
        json.dump(decision.to_dict(), f, indent=2)

    # ---- 8. Plots ----
    plot_R_vs_gap(domains, R_vec, gap_vec, spear.rho, plots_dir / "R_vs_gap.png")
    plot_per_layer_R(per_layer_by_domain, plots_dir / "per_layer_R.png")
    plot_method_losses(losses_by_domain_method, plots_dir / "method_losses.png")
    if random_ctrl["per_trial_rho"]:
        plot_random_subspace_null(spear.rho, random_ctrl["per_trial_rho"], plots_dir / "random_subspace_null.png")

    logger.info(f"DECISION: {decision.decision} ({'; '.join(decision.reasons)})")
    print(json.dumps(decision.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
