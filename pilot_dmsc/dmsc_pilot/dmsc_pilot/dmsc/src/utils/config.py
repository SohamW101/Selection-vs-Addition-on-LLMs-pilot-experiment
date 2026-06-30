"""YAML config loading with includes (so configs/pilot.yaml can reference
sub-configs by path). Uses OmegaConf for ergonomic dotted access."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml
from omegaconf import DictConfig, OmegaConf


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(p: str | os.PathLike, root: Path | None = None) -> Path:
    """Resolve a possibly-relative path against the repo root."""
    root = root or REPO_ROOT
    p = Path(p)
    return p if p.is_absolute() else (root / p).resolve()


def load_yaml(path: str | os.PathLike) -> Dict[str, Any]:
    path = resolve_path(path)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _inline_references(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Walk the config tree and replace any leaf that is a string ending in
    ``.yaml`` (and points at an existing file) with its parsed contents. This
    lets ``pilot.yaml`` say ``model: configs/model/pythia-1.4b.yaml`` instead
    of inlining the whole sub-config."""
    if isinstance(cfg, dict):
        out: Dict[str, Any] = {}
        for k, v in cfg.items():
            out[k] = _inline_references(v)
        return out
    if isinstance(cfg, list):
        return [_inline_references(x) for x in cfg]
    if isinstance(cfg, str) and cfg.endswith(".yaml"):
        candidate = resolve_path(cfg)
        if candidate.is_file():
            return _inline_references(load_yaml(candidate))
    return cfg


def load_pilot_config(path: str | os.PathLike = "configs/pilot.yaml") -> DictConfig:
    """Load the canonical pilot config and inline all sub-config references.

    The returned object is an :class:`OmegaConf` :class:`DictConfig`, supporting
    dotted access (``cfg.experiment.name``) and structured iteration.
    """
    raw = load_yaml(path)
    inlined = _inline_references(raw)
    cfg = OmegaConf.create(inlined)
    return cfg


def save_resolved_config(cfg: DictConfig, out_path: str | os.PathLike) -> None:
    """Dump the *fully resolved* config next to experiment results, for
    reproducibility."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(OmegaConf.to_yaml(cfg))
