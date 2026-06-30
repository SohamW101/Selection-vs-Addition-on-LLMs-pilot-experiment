"""
Orchestrator: sweep all (method × dataset × N × seed) cells via subprocess.

Phase 4 addition: the Wanda step runs *twice* per cell — once with
calib_mode=strict (headline) and once with calib_mode=unlabeled
(asymmetric-data ablation arm). Both arms write to distinct result subdirs
(results/<dataset>/wanda_strict/... vs results/<dataset>/wanda_unlabeled/...).

SEAP addition: the seap method is a single logical run per cell, but the
inner script sweeps a cartesian grid over the SEAP hyperparameters listed
under `seap:` in the config. Result files are tagged with a deterministic
config-string suffix so skip-existing works correctly.

Usage:
    python scripts/run_all.py                          # full grid
    python scripts/run_all.py --methods seap           # only SEAP
    python scripts/run_all.py --methods baseline lora seap
    python scripts/run_all.py --methods wanda          # both wanda arms
    python scripts/run_all.py --skip-existing          # resume safely
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils import load_config  # noqa: E402


# Logical method names → (script, extra args, output dir name)
# wanda is expanded into two arms by the orchestrator.
METHOD_SCRIPTS = {
    "baseline":         ("run_baseline.py",    [],                                "baseline"),
    "wanda_strict":     ("run_wanda.py",       ["--calib-mode", "strict"],        "wanda_strict"),
    "wanda_unlabeled":  ("run_wanda.py",       ["--calib-mode", "unlabeled"],     "wanda_unlabeled"),
    "random_mask":      ("run_random_mask.py", [],                                "random_mask"),
    "lora":             ("run_lora.py",        [],                                "lora"),
    "seap":             ("run_seap.py",        [],                                "seap"),
}

# "wanda" as a logical shortcut runs both arms.
LOGICAL_GROUPS = {
    "wanda": ["wanda_strict", "wanda_unlabeled"],
    "all":   ["baseline", "wanda_strict", "wanda_unlabeled", "random_mask", "lora", "seap"],
}


def expand_methods(arg_methods):
    out = []
    for m in arg_methods:
        if m in LOGICAL_GROUPS:
            out.extend(LOGICAL_GROUPS[m])
        else:
            out.append(m)
    # Dedup but preserve order.
    seen, result = set(), []
    for m in out:
        if m not in seen and m in METHOD_SCRIPTS:
            seen.add(m); result.append(m)
    return result


def _seap_expected_files(cfg, dataset, n, seed):
    """SEAP runs an inner sweep. To support --skip-existing correctly we
    enumerate every tag the inner sweep will produce and only skip the
    whole cell if every file exists. If any are missing, re-run the cell
    (the runner itself overwrites and is fast on cached models)."""
    import itertools

    seap = cfg.get("seap", {})

    def _l(v, default):
        v = seap.get(v, default)
        return list(v) if isinstance(v, (list, tuple)) else [v]

    sparsities = _l("sparsity", [0.20])
    score_methods = _l("score_method", ["WIFV"])
    strategies = _l("sparsity_strategy", ["logistic"])
    x0s = _l("logistic_x0", [0.3])
    ks = _l("logistic_k", [1.0])
    lss = _l("logistic_lambda_scale", [None])
    calib_modes = _l("calib_mode", ["strict"])
    calib_texts = _l("calibration_text", ["question_only"])
    protect_head = int(seap.get("protect_head", 0))
    protect_tail = int(seap.get("protect_tail", 1))
    hcw = bool(seap.get("head_cost_weighting", True))

    from src.utils import result_path

    # Reproduce the runner's tag logic — keep in sync with run_seap.py:_config_tag.
    def tag(sp, sm, strat, cm, ct, x0, k, ls):
        parts = [f"sp{float(sp):.2f}", str(sm), str(strat),
                 f"calib-{cm}", f"ct-{ct}"]
        if strat == "logistic":
            ls_tag = "auto" if ls is None else f"{float(ls):.2f}"
            parts += [f"x0{float(x0):.2f}", f"k{float(k):.2f}", f"L{ls_tag}"]
        if strat == "global":
            parts.append(f"hcw{int(bool(hcw))}")
        if protect_head or protect_tail != 1:
            parts.append(f"ph{protect_head}pt{protect_tail}")
        return "_".join(parts)

    files = []
    seen = set()
    for sp, sm, strat, cm, ct in itertools.product(
            sparsities, score_methods, strategies, calib_modes, calib_texts):
        if strat == "logistic":
            for x0, k, ls in itertools.product(x0s, ks, lss):
                t = tag(sp, sm, strat, cm, ct, x0, k, ls)
                if t in seen: continue
                seen.add(t)
                files.append(result_path(cfg, method="seap", dataset=dataset,
                                          n=n, seed=seed, extra=t))
        else:
            t = tag(sp, sm, strat, cm, ct, x0s[0], ks[0], lss[0])
            if t in seen: continue
            seen.add(t)
            files.append(result_path(cfg, method="seap", dataset=dataset,
                                      n=n, seed=seed, extra=t))
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    parser.add_argument("--datasets", nargs="+",
                        default=["medqa", "pubmedqa", "arc_easy"])
    parser.add_argument("--methods", nargs="+",
                        default=["baseline", "wanda", "random_mask", "lora", "seap"],
                        help="Methods to run. 'wanda' expands to "
                             "[wanda_strict, wanda_unlabeled]. 'all' to everything.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--ns", nargs="+", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seeds = args.seeds or cfg["seeds"]
    ns = args.ns or cfg["n_values"]
    methods = expand_methods(args.methods)

    plan = []
    for dataset in args.datasets:
        for seed in seeds:
            for method in methods:
                if method == "baseline":
                    plan.append((method, dataset, seed, None))
                else:
                    for n in ns:
                        plan.append((method, dataset, seed, n))

    print(f"[orchestrator] planned {len(plan)} runs.")
    for i, (method, dataset, seed, n) in enumerate(plan):
        script_name, extra_args, out_dirname = METHOD_SCRIPTS[method]
        script = ROOT / "scripts" / script_name
        cmd = [sys.executable, str(script),
               "--config", args.config,
               "--dataset", dataset,
               "--seed", str(seed)] + list(extra_args)
        if n is not None:
            cmd += ["--n", str(n)]

        if args.skip_existing:
            from src.utils import result_path
            n_for_path = n if n is not None else 0
            if method == "random_mask":
                expected = [result_path(cfg, method=out_dirname, dataset=dataset,
                                        n=n_for_path, seed=seed, extra="run0")]
            elif method == "seap":
                expected = _seap_expected_files(cfg, dataset, n_for_path, seed)
            else:
                expected = [result_path(cfg, method=out_dirname, dataset=dataset,
                                        n=n_for_path, seed=seed)]
            if all(p.exists() for p in expected):
                print(f"[{i+1}/{len(plan)}] skip (exists): {len(expected)} file(s)")
                continue

        print(f"\n[{i+1}/{len(plan)}] $ {' '.join(cmd)}")
        if args.dry_run:
            continue
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"[orchestrator] run failed (rc={rc}): {cmd}", file=sys.stderr)


if __name__ == "__main__":
    main()