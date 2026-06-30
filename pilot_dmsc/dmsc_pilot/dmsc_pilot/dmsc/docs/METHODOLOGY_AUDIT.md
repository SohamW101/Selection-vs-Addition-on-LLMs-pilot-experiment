# Methodology Audit

This document is the result of acting as a *skeptical NeurIPS reviewer* on our own
codebase. For each potential source of bias, leakage, or unfair comparison we list:

1. the concern,
2. the specific risk it would create for the scientific claim, and
3. the concrete mitigation in this repository (with file references).

If a reviewer can point at any of these issues and we cannot show a corresponding
mitigation, the pilot result is not publishable. We have therefore tried to be
exhaustive about reviewer-level concerns rather than just "things that
happened to come up during implementation".

---

## 1. Leakage between the basis and the rest of the pipeline

| Concern | Risk | Mitigation |
|---|---|---|
| The basis sample (used to fit `P_l`) overlaps the domain training data | `R` would be artificially low because the basis already contains domain-specific directions | The basis is drawn from `monology/pile-uncopyrighted` **validation** split (`configs/pilot.yaml::compatibility.base_corpus`). Domain datasets (CNN/DailyMail, PubMedQA, MBPP+HumanEval, ClinTox) are entirely disjoint from The Pile by construction; cross-checked at audit time (`scripts/00_validate_datasets.py`). |
| Compatibility scores leak into training | If `R` is used to pick the LR / steps / target modules for a particular domain, the "a-priori" claim collapses | The Branch-A and Branch-B scripts share **no** state besides the frozen base model itself. `scripts/03_train_adapter.py` never reads `results/compatibility_scores.json` or `runs/activations/`. |
| Validation activations leak into the basis | The basis would inadvertently know the val distribution | We extract activations on the **training** split when computing `R` (`scripts/02_compute_compatibility.py`). The val split is never seen by Branch A. |

## 2. Train ↔ validation contamination per domain

| Domain | Risk | Mitigation |
|---|---|---|
| `news` (CNN/DailyMail) | duplicate articles across splits | `_dedupe()` by sha-256 of article text in `src/data/loaders.py`; `_load_news` further drops any val article whose hash appears in train. |
| `pubmedqa` | the `LONG_ANSWER` may be quoted verbatim inside the `CONTEXTS`, leaking the answer into the prompt | `drop_if_long_answer_in_context: true` in `configs/domains/pubmedqa.yaml` removes those rows. |
| `code` | MBPP train solutions may match HumanEval canonical solutions (HumanEval is the val set!) | `decontaminate_against_val: true` drops train rows whose `code` matches any HumanEval `canonical_solution` (string-equality after stripping). |
| `smiles` | identical SMILES strings could appear in both ClinTox train and test | `drop_train_in_val: true` removes train rows whose canonicalised string equals any val string. |

All four checks are exercised automatically by `scripts/00_validate_datasets.py`, which writes
`results/audit_<domain>.json` and exits non-zero on any ERROR-level finding.

## 3. Multiple-choice / option-letter leakage

The brief explicitly mentions A/B/C/D shortcuts.

| Domain | Risk | Mitigation |
|---|---|---|
| `pubmedqa` | The original PubMedQA has yes/no/maybe categorical labels. A free-form prompt with these labels would expose option-letter shortcuts. | We **discard** the categorical label and train as free-form completion of `LONG_ANSWER`. The prompt is masked out of the loss (`loss_on_prompt: false`). The dataset auditor scans 50 sampled training sequences for the regexes `\b[A-D]\)\s` and `(answer|option)\s*[:=]\s*[A-D]` and reports any hits (`src/data/validation.py`). |
| Other domains | None contain multiple-choice formatting. | n/a |

If a future variant of the pilot re-introduces a multiple-choice domain, we will randomize option
ordering per sample (and update the label accordingly) before tokenisation — the auditor will fail
loudly otherwise.

## 4. Identical optimisation budget across methods

| Knob | Value | Why it must be identical |
|---|---|---|
| Optimizer | AdamW, β = (0.9, 0.999), ε = 1e-8, weight_decay = 0 | A different optimizer between IA³ and LoRA would conflate "adapter family" with "optimizer" effects. |
| LR schedule | cosine with 50-step linear warmup | Same as above. |
| Total steps | 600 | Pre-registered. |
| Batch size × grad_accum | 8 × 2 = 16 effective | Same gradient signal-to-noise. |
| Sequence length | 512 (256 for SMILES) | SMILES are short; padding to 512 would waste compute and is documented in `configs/domains/smiles.yaml`. |
| Training tokens | identical per domain: `n_train_sequences × seq_len = 5000 × 512 = 2.56M` (and `5000 × 256 = 1.28M` for SMILES — flagged as a deviation; see §7). |
| LR sweep grid | `[1e-4, 3e-4, 1e-3, 3e-3]` — same for every method on every domain | Removes the "method X just had a worse LR" confound. The reported per-(domain, method, seed) loss is the **LR-sweep minimum** (`scripts/05_analyze.py::_best_lr_per_seed`). |
| Eval cadence | every 100 steps | Identical history granularity across methods. |
| Precision | bf16 | Identical numerical regime. |

Anything that *cannot* be identical — for example, IA³ targets a smaller module set
(`key`, `value`, `dense_h_to_4h`) than LoRA (`query, key, value, dense, dense_h_to_4h, dense_4h_to_h`)
— is documented in the corresponding YAML and discussed under "limitations" in the paper draft.

## 5. Loss formulation fairness

| Concern | Mitigation |
|---|---|
| Including the prompt span in the loss would let QA/code domains trivially minimise loss by predicting the (visible) prompt tokens | All QA/code domains set `loss_on_prompt: false`; the data loader emits a per-token `loss_mask` that is 0 over the prompt and 1 over the answer/code. `_masked_lm_loss` in `src/finetuning/trainer.py` honours this mask, both during training AND validation. |
| The base PPL control variable must use the same loss mask, or partialling-out is invalid | `src/evaluation/perplexity.py` uses the **same** masked-loss function as Branch B. |
| Unequal val-sequence lengths bias the per-epoch loss | Token-weighted accumulation: `_masked_lm_loss` returns a per-token mean, and the eval loop weights the running mean by the number of unmasked tokens per batch. |

## 6. Adversarial controls

All three controls are mandatory in `scripts/05_analyze.py`:

* **Random-subspace control.** For each layer we replace `P_l` with a random orthonormal `k_l`-dim
  projector (same `k_l`, same centring). We sample 20 such "twins" and re-score the four domains.
  The PROCEED rule requires the **max** absolute Spearman ρ over these 20 trials to fall under
  `random_subspace_max = 0.2`. Implementation: `PCAResidualMetric.make_random_subspace_metric`.
* **Shuffled-domain null.** Exact permutation null over the 4! = 24 domain orderings of `ΔL`. The
  two-sided p-value is written to `results/correlations.json::shuffled_domain_null`.
* **PPL partial-correlation.** `partial_spearman(R, ΔL | base_PPL)` is computed and required to be
  ≥ 0.5 for PROCEED. The KILL rule fires automatically if `|partial-ρ| ≤ 0.1` — i.e. PPL alone
  explains the observed correlation.

Each control is plotted (`plots/random_subspace_null.png`) so a reviewer can inspect the null
distribution visually.

## 7. Documented deviations from the proposal

The pilot intentionally narrows the proposal's scope to stay within a 5–7 day, single-L40 budget.

| Deviation | Justification |
|---|---|
| 4 domains instead of 12-16 | Pilot is *kill-or-proceed*; full domain set is not necessary to decide whether the central hypothesis is worth pursuing. |
| 1 base model (Pythia-1.4B) instead of 4 | Cross-architecture and scaling are deferred to post-pilot. Pythia is chosen because The Pile (its pretraining set) is public, so the basis sample is genuine pretraining-distribution data. |
| DoRA and Full FT omitted | DoRA and Full FT are not needed to test the **gain-vs-LoRA** rank ordering that the pilot's H1 names. They are part of the planned post-pilot ablation. |
| Token-averaged activations only | `per_token=True` is a planned ablation; the current activation cache stores only token-averages. The interface (`per_token`) is already in `PCAResidualMetric.__init__`. |
| SMILES uses seq_len 256 vs 512 elsewhere | SMILES strings are typically ≤ 100 tokens; padding to 512 wastes compute and does not change the loss-per-real-token. We compensate by using twice as many SMILES sequences to keep the *real-token* training budget comparable. |
| `code` and `smiles` are upsampled with replacement | Keeps the *number of optimisation steps* identical across domains (the alternative — early stopping on the smaller domains — would create a method × budget interaction). The number of *unique* problems is reported alongside the loss. |

## 8. Reproducibility

* All RNGs (Python, NumPy, PyTorch, CUDA) are seeded in `src/utils/seeding.py::set_global_seed`.
* `torch.use_deterministic_algorithms(True, warn_only=True)` and
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` are set in `deterministic_setup` *before* CUDA initialisation.
* Dataset revisions are pinned in each domain YAML (`revision: "main"` — replaceable with explicit
  commit hashes in CI).
* Library versions are pinned in `requirements.txt`.
* `run_pilot.sh` reproduces every output from scratch with a single command.

## 9. Pre-registration

The decision rule is in `configs/pilot.yaml::analysis.decision_rule` and is read at analysis time by
`src/analysis/decision.py::apply_decision_rule`. The thresholds (`spearman_min`, `partial_spearman_min`,
`random_subspace_max`, `spearman_max`, `partial_spearman_near_zero_abs`) are exactly the numbers from
the pilot plan §2.7. The analysis script writes `results/pilot_decision.json` with one of
`{PROCEED, INCONCLUSIVE, KILL}` and the human-readable reasons.

## 10. What this audit *cannot* guarantee

* That the chosen four domains are a representative sample of the full domain space. The pilot is
  explicit about this — it tests *only* the rank ordering on these four. The post-pilot phase must
  expand to the full proposal-level set.
* That HuggingFace dataset mirrors are immutable. `revision: "main"` is a moving target; for a
  paper-ready release we recommend resolving to explicit commit SHAs.
* Bit-exact GPU reproducibility on a different host. Deterministic algorithms reduce, but do not
  fully eliminate, host-to-host variation on CUDA. Seed averaging (3 seeds) partially compensates.

---

_Last updated to match repository version_ `0.1.0`.
