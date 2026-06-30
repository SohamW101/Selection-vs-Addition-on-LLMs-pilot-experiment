#!/usr/bin/env bash
# One-command reproduction of the DMSC pilot.
#
# Usage:
#     bash scripts/run_pilot.sh [path/to/config.yaml]
#
# Default config: configs/pilot.yaml
#
# This script intentionally errors out on the first failed step ("set -e") and
# echos every command ("set -x") so that the log is self-documenting.

set -euo pipefail

CONFIG="${1:-configs/pilot.yaml}"
echo "==> Using config: ${CONFIG}"

# Make src importable as a top-level package
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM="false"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

mkdir -p runs logs results plots

echo "==> 0. Dataset / leakage audit"
python scripts/00_validate_datasets.py --config "${CONFIG}"

echo "==> 1. Build pretrained activation basis (Branch A)"
python scripts/01_build_basis.py --config "${CONFIG}"

echo "==> 2. Compute compatibility scores R(model, D) (Branch A)"
python scripts/02_compute_compatibility.py --config "${CONFIG}"

echo "==> 3. Train adapters (Branch B) — domain x method x seed x lr"
# Parse the seed list, method list, lr list from the config so the orchestration
# stays config-driven. We use Python to print a JSON-shaped grid.
GRID=$(python - <<PYEOF
import json, yaml, sys
from pathlib import Path
def inline(c, root=Path("${CONFIG}").parent):
    if isinstance(c, dict): return {k: inline(v, root) for k, v in c.items()}
    if isinstance(c, list): return [inline(x, root) for x in c]
    if isinstance(c, str) and c.endswith(".yaml"):
        p = Path(c)
        if not p.is_absolute(): p = Path("${CONFIG}").parent.parent / c
        if p.is_file():
            with open(p) as f: return inline(yaml.safe_load(f), root)
    return c
with open("${CONFIG}") as f: cfg = inline(yaml.safe_load(f))
domains = [d["id"] for d in cfg["domains"]]
methods = [m["name"] for m in cfg["finetuning"]["methods"]]
seeds = cfg["experiment"]["seeds"]
lrs = cfg["finetuning"]["optimization"]["learning_rate_sweep"]
for d in domains:
  for m in methods:
    for s in seeds:
      for lr in lrs:
        print(f"{d}|{m}|{s}|{lr}")
PYEOF
)

echo "${GRID}" | while IFS='|' read -r DOM MET SEED LR; do
  [ -z "${DOM}" ] && continue
  echo "    -> domain=${DOM} method=${MET} seed=${SEED} lr=${LR}"
  python scripts/03_train_adapter.py --config "${CONFIG}" \
      --domain "${DOM}" --method "${MET}" --seed "${SEED}" --lr "${LR}"
done

echo "==> 4. Base-model PPL on each domain val split (control variable)"
python scripts/04_evaluate.py --config "${CONFIG}"

echo "==> 5. Analyse + write decision"
python scripts/05_analyze.py --config "${CONFIG}"

echo ""
echo "==> Done. Decision:"
cat results/pilot_decision.json
