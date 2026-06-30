# DMSC — Domain–Model Span Compatibility (Pilot)

**Project:** _An a-priori predictor of when fine-tuning needs new representational directions._

This repository implements the **falsification-first pilot** for the hypothesis that an intrinsic
compatibility relationship `R(model, domain)` — computed _without any training_ from a few hundred
unlabeled examples — predicts the **gap between span-preserving (gain-modulation) and span-expanding
(LoRA) adaptation** on a target domain `D`.

The pilot is designed to be **runnable end-to-end on a single NVIDIA L40 (48 GB) in 5–7 days** and is
structured as the foundation for a future research paper. The codebase is deliberately built so the
notion of *compatibility metric* is a modular interface — the first concrete implementation is the
**activation-space PCA residual**, but **SAE residual, CKA, Jacobian, Fisher overlap**, or other
estimators can be added later without touching the rest of the pipeline.

> ⚠️ **This is a *kill-or-proceed* pilot.** The repository is **not** trying to obtain a positive result.
> Decision criteria (PROCEED / INCONCLUSIVE / KILL) are pre-registered in `configs/pilot.yaml` and the
> analysis script will report them honestly even when they imply that the hypothesis should be abandoned.

---

## 1. Repository layout

```
dmsc/
├── configs/                         # All experiment configuration (YAML, no hard-coded constants)
│   ├── pilot.yaml                   #   the canonical pilot config (4 domains, Pythia-1.4B, 3 seeds)
│   ├── model/pythia-1.4b.yaml
│   ├── domains/{news,pubmedqa,code,smiles}.yaml
│   ├── compatibility/pca_residual.yaml
│   └── finetuning/{ia3,lora_r4,lora_r16,lora_r64}.yaml
├── src/
│   ├── data/                        # Dataset loading, preprocessing, leakage audits
│   ├── models/                      # Base-model + activation-extraction wrapper
│   ├── compatibility/               # Modular compatibility-metric interface + PCAResidual impl
│   ├── finetuning/                  # IA³ and LoRA wiring under identical optimization settings
│   ├── evaluation/                  # Validation loss / PPL / adaptation-gap computation
│   ├── analysis/                    # Spearman, partial-rank, bootstrap, controls, plots
│   └── utils/                       # Determinism, logging, activation caching
├── scripts/
│   ├── 00_validate_datasets.py      # Branch-0: contamination, duplicates, leakage audits
│   ├── 01_build_basis.py            # Branch-A: build pretrained activation basis (no training)
│   ├── 02_compute_compatibility.py  # Branch-A: compute R(model, domain) per layer
│   ├── 03_train_adapter.py          # Branch-B: train one (domain, method, seed) combination
│   ├── 04_evaluate.py               # Branch-B: evaluate one adapter checkpoint
│   ├── 05_analyze.py                # Combine A + B; compute correlations, controls, plots
│   └── run_pilot.sh                 # One-command end-to-end reproduction
├── tests/                           # Unit + sanity tests
├── plots/                           # Generated figures (created at runtime)
├── results/                         # JSON artifacts (created at runtime)
├── docs/
│   └── METHODOLOGY_AUDIT.md         # Full leakage / bias / fairness audit
├── requirements.txt
└── README.md
```

---

## 2. The two scientific branches (must remain independent)

### Branch A — Compatibility estimation (NO training)
1. Load frozen pretrained model (Pythia-1.4B).
2. Cache layer-`l` **post-block residual-stream** activations on a *base* sample
   (held-out Pile-validation tokens). This defines `X_base^l`.
3. SVD of token-averaged `X_base^l`; keep the smallest `k_l` such that singular values
   capture `η = 0.99` of the energy. This yields the projector `P_l = U_k U_kᵀ`.
4. Cache layer-`l` activations on each *domain* `D`. This defines `X_D^l`.
5. Compute the **out-of-span residual**

   $$R_D^l = \frac{\lVert X_D^l - P_l X_D^l \rVert_F^2}{\lVert X_D^l \rVert_F^2}$$
6. Aggregate across layers (mean over mid-to-late layers by default; per-layer values are also kept).

### Branch B — Adaptation gap
1. Independently fine-tune Pythia-1.4B on each domain `D` with four methods under **identical**
   optimizer, scheduler, batch size, sequence length, training-token budget, and evaluation schedule:
   * **IA³** (gain-only / span-preserving)
   * **LoRA-r4**, **LoRA-r16**, **LoRA-r64** (span-expanding)
2. For each (domain, method, seed) record validation cross-entropy on the held-out 500-sequence split.
3. The **adaptation gap** for a domain is `ΔL(D) = L_IA3*(D) − min_r L_LoRA-r*(D)` averaged over seeds.

### Final analysis (only after both branches finish)
* Spearman `ρ(R, ΔL)` across the 4 domains with 95% bootstrap CI over seeds.
* Partial Spearman controlling for **base-model PPL on D**.
* **Random-subspace control**: replace `P_l` with a random `k_l`-dim projector; correlation should
  collapse.
* **Shuffled-domain control**: permute domain labels of `ΔL`; the observed correlation must lie
  outside the null distribution.

> **The compatibility estimator must never influence training.** The two branches are run by
> separate scripts (`02_compute_compatibility.py` vs `03_train_adapter.py`) and never share state.

---

## 3. Hardware constraints (single L40, ~48 GB VRAM)

* Pythia-1.4B in **bf16** = ~2.8 GB weights; LoRA-r64 adapters add ≤ ~120 MB.
* Sequence length 512, batch size 8, gradient-accumulation 2 → ~16 effective.
* Activation caching uses **token-averaged** activations (one `d_model`-vector per sequence per layer)
  written to disk in `float16`, which keeps the basis-construction memory at ~`n × d_model × 2` bytes
  per layer (≈ 20 MB / layer for `n = 10 000`, `d_model = 2048`).
* No full-activation tensor of shape `[B, T, d_model]` is ever kept across batches.

---

## 4. One-command reproduction

```bash
# 1. (once) create a Python 3.11 env and install pinned deps
pip install -r requirements.txt

# 2. run the full pilot (Branch A + Branch B + analysis); checkpoints/logs into ./runs, plots into ./plots
bash scripts/run_pilot.sh configs/pilot.yaml

# 3. read the auto-generated decision report
cat results/pilot_decision.json
```

The decision report contains a single explicit field:

```json
{ "decision": "PROCEED" | "INCONCLUSIVE" | "KILL", "reasons": [ ... ] }
```

The decision rule is pre-registered (`configs/pilot.yaml`):

* **PROCEED**: `ρ(R, ΔL) > 0.8` **and** partial-`ρ` controlling PPL `> 0.5` **and** random-subspace
  control `< 0.2` (all on mean-of-3-seeds).
* **KILL**: `ρ < 0.4`, or random-subspace control competitive, or PPL alone explains the gap
  (partial-`ρ ≈ 0`).
* Otherwise **INCONCLUSIVE**.

---

## 5. Determinism / reproducibility

* All Python, NumPy, PyTorch and CUDA RNGs are seeded (`src/utils/seeding.py`).
* `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
* All hyperparameters are **YAML-driven** — no constants inside `.py` files.
* Dataset versions are pinned via `datasets` revisions and SHA-256 checksums of the raw splits.
* `pip-compile`-style `requirements.txt` pins exact versions.

---

## 6. Methodological audit

A full audit of every leakage / bias / unfair-comparison risk we considered, and the mitigation
applied, lives at [`docs/METHODOLOGY_AUDIT.md`](docs/METHODOLOGY_AUDIT.md). A short summary:

* **Identical optimization budget** across IA³ and all LoRA ranks (same optimizer, LR-sweep grid,
  schedule, batch, sequence length, training-token budget, eval cadence).
* **No leakage between basis and evaluation**: the Pile sample used to build `P_l` is drawn from the
  **validation** split of The Pile and is disjoint from all domain training and validation sets;
  domain validation is held out before any tokenisation.
* **No option-letter leakage in PubMedQA**: the dataset is converted to free-form completion of the
  long answer (no A/B/C/D letters in the prompt).
* **Truncation audit**: every example is checked that the answer-bearing span is preserved.
* **Random-subspace + shuffled-domain controls** are mandatory in `05_analyze.py`.
* **No information flow from `R` to training** (separate scripts, separate output directories,
  independent seed streams).
* **Pre-registered decision rule** — the analysis script writes `pilot_decision.json` automatically,
  including a `KILL` verdict if the criteria fail.

---

## 7. Extending the compatibility metric (forward-looking)

`src/compatibility/base.py` exposes:

```python
class CompatibilityMetric(ABC):
    def fit(self, base_activations: ActivationCache) -> None: ...
    def score(self, domain_activations: ActivationCache) -> Dict[str, float]: ...
```

The pilot implements `PCAResidualMetric`. To add e.g. a CKA or SAE-residual variant:

1. Subclass `CompatibilityMetric`.
2. Register it in `src/compatibility/__init__.py` under a new key.
3. Reference the new key in `configs/compatibility/<your_metric>.yaml`.

No other code needs to change.

---

## 8. Limitations and deviations from the proposal

* The pilot covers **4 domains and 1 model** by design — the full proposal lists 12-16 domains and
  4 models. Cross-architecture and scaling controls are deferred to the post-pilot phase.
* DoRA and full fine-tuning are **not** in the pilot (cost) and are deferred. The pilot only
  compares **IA³ (gain-only)** vs **LoRA-{4,16,64}** as in the pilot plan.
* The pilot uses **token-averaged** activations for SVD (one vector per sequence per layer). The full
  proposal also explores per-token SVD; we keep that as an ablation toggle (`per_token: false` by default).
* All deviations are listed and justified in `docs/METHODOLOGY_AUDIT.md` §7.
