"""Activation cache shared by Branch A.

Memory model
------------
We never hold a full ``[B, T, d_model]`` tensor in memory across batches. For
each layer we compute a *token-averaged* activation per sequence (one
``d_model``-vector per sequence per layer) and stream them to disk in
``float16``. The on-disk format is one ``.npy`` per layer, of shape
``(n_sequences, d_model)``. A small ``index.json`` records the mapping from
domain → layer file.

This file is intentionally minimal — we do NOT depend on safetensors or h5 to
keep the dependency surface small and the format trivially auditable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np


@dataclass
class ActivationCacheIndex:
    """In-memory index of an activation cache directory."""
    root: Path
    domain_id: str
    n_layers: int
    n_sequences: int
    d_model: int
    layer_files: Dict[int, str]

    @classmethod
    def from_json(cls, root: Path) -> "ActivationCacheIndex":
        with open(root / "index.json", "r", encoding="utf-8") as f:
            j = json.load(f)
        return cls(
            root=root,
            domain_id=j["domain_id"],
            n_layers=j["n_layers"],
            n_sequences=j["n_sequences"],
            d_model=j["d_model"],
            layer_files={int(k): v for k, v in j["layer_files"].items()},
        )

    def to_json(self) -> None:
        with open(self.root / "index.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "domain_id": self.domain_id,
                    "n_layers": self.n_layers,
                    "n_sequences": self.n_sequences,
                    "d_model": self.d_model,
                    "layer_files": {str(k): v for k, v in self.layer_files.items()},
                },
                f,
                indent=2,
            )


class ActivationCacheWriter:
    """Streaming writer for token-averaged activations.

    Usage:
        writer = ActivationCacheWriter(root, domain_id, n_sequences, n_layers, d_model)
        for batch in loader:
            acts = model.forward_with_hidden_states(batch)   # (B, L, d_model) token-averaged
            writer.write_batch(acts)
        writer.close()
    """

    def __init__(
        self,
        root: str | Path,
        domain_id: str,
        n_sequences: int,
        n_layers: int,
        d_model: int,
        dtype: str = "float16",
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.domain_id = domain_id
        self.n_sequences = n_sequences
        self.n_layers = n_layers
        self.d_model = d_model
        self.dtype = np.dtype(dtype)
        # Pre-allocate per-layer memory-mapped arrays
        self._arrays: List[np.memmap] = []
        self._files: Dict[int, str] = {}
        for li in range(n_layers):
            fname = f"layer_{li:03d}.npy"
            full = self.root / fname
            arr = np.lib.format.open_memmap(
                full,
                mode="w+",
                dtype=self.dtype,
                shape=(n_sequences, d_model),
            )
            self._arrays.append(arr)
            self._files[li] = fname
        self._cursor = 0

    def write_batch(self, layer_acts: np.ndarray) -> None:
        """layer_acts: shape (B, n_layers, d_model), token-averaged, float16."""
        assert layer_acts.ndim == 3, layer_acts.shape
        b, L, d = layer_acts.shape
        assert L == self.n_layers and d == self.d_model, (L, d, self.n_layers, self.d_model)
        end = self._cursor + b
        if end > self.n_sequences:
            raise RuntimeError(
                f"ActivationCacheWriter overflow: writing {b} rows past {self.n_sequences}"
            )
        for li in range(self.n_layers):
            self._arrays[li][self._cursor:end] = layer_acts[:, li, :].astype(self.dtype)
        self._cursor = end

    def close(self) -> ActivationCacheIndex:
        for a in self._arrays:
            a.flush()
        idx = ActivationCacheIndex(
            root=self.root,
            domain_id=self.domain_id,
            n_layers=self.n_layers,
            n_sequences=self._cursor,        # truncate index if we wrote fewer rows
            d_model=self.d_model,
            layer_files=self._files,
        )
        idx.to_json()
        return idx


class ActivationCache:
    """Read-only view over a written cache. Layers are loaded on demand."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.index = ActivationCacheIndex.from_json(self.root)

    @property
    def domain_id(self) -> str:
        return self.index.domain_id

    @property
    def n_layers(self) -> int:
        return self.index.n_layers

    @property
    def d_model(self) -> int:
        return self.index.d_model

    @property
    def n_sequences(self) -> int:
        return self.index.n_sequences

    def layer(self, layer_idx: int, dtype: Optional[np.dtype] = None) -> np.ndarray:
        """Return the (n_sequences, d_model) array for one layer."""
        fname = self.index.layer_files[layer_idx]
        arr = np.load(self.root / fname, mmap_mode="r")
        if dtype is not None and arr.dtype != dtype:
            arr = arr.astype(dtype)
        # Drop any unfilled rows
        return np.asarray(arr[: self.n_sequences])

    def iter_layers(self) -> Iterator[tuple[int, np.ndarray]]:
        for li in sorted(self.index.layer_files.keys()):
            yield li, self.layer(li)
