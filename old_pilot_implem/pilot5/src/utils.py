"""
Seeding, IO, config loading, logging. Boring helpers — no experiment logic.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | os.PathLike) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_json(obj: Dict[str, Any], path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: str | os.PathLike) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def result_path(cfg: Dict[str, Any], method: str, dataset: str,
                n: int, seed: int, extra: str = "") -> Path:
    suffix = f"_{extra}" if extra else ""
    p = Path(cfg["output_dir"]) / dataset / method / f"N{n}_seed{seed}{suffix}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def device_report() -> str:
    if not torch.cuda.is_available():
        return "CUDA not available — running on CPU (this will be very slow)."
    free, total = torch.cuda.mem_get_info()
    return (f"CUDA device {torch.cuda.current_device()}: "
            f"{torch.cuda.get_device_name()} "
            f"({free/1e9:.1f} / {total/1e9:.1f} GB free).")
