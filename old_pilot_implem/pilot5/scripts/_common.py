"""
Shared bootstrap: argparse + config loading + path setup. (Same as Phase 3.)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import load_config, device_report  # noqa: E402


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"),
                   help="Path to YAML config.")
    p.add_argument("--dataset", required=True,
                   choices=["medqa", "pubmedqa", "arc_easy",
                            "mathqa", "arc_challenge"],
                   help="Which dataset to evaluate on.")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--n", type=int, default=None,
                   help="Number of training examples N (ignored for baseline).")
    return p


def load(args):
    cfg = load_config(args.config)
    print(device_report())
    return cfg