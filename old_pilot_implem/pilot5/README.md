# Pilot v5 — Subtractive vs Additive Domain Adaptation

On top of below details for transition from phase 3 to 4, phase 5 adds SEAP as a selection method.

# SEAP add-on for pilot4

This bundle adds SEAP (Sparse Expert Activation Pruning,
[arXiv:2503.07605](https://arxiv.org/abs/2503.07605),
[github](https://github.com/IAAR-Shanghai/SEAP)) to the pilot4 codebase
as a new selection-front method, sitting alongside Wanda and random_mask.

It is purely additive: nothing in the existing baseline / Wanda / LoRA /
random-mask paths changes. The result-aggregation / plotting pipeline is
extended to also pick up SEAP rows, without altering existing columns.

## Files in this bundle

```
src/seap.py                        # NEW   the SEAP method (calibration, scoring, masks, apply)
scripts/run_seap.py                # NEW   per-cell SEAP runner + inner hyperparam sweep
configs/default.yaml               # CHG   adds a `seap:` block with the sweep grid
scripts/run_all.py                 # CHG   registers `seap` as a method; skip-existing handles tags
scripts/aggregate.py               # CHG   carries SEAP-specific columns into summary.csv/.txt
SEAP_README.md                     # this file
```

This is **Phase 4** of the pilot. It is a targeted rewrite of Phase 3 that
fixes the issues uncovered in the Phase 3 analysis (see `ANALYSIS.md`). The
three big ones, in priority order:

1. **Scoring was letter-token-classification, not content-likelihood.** Both
   the eval scorer *and* the LoRA training target read/wrote only the
   single answer letter `{A,B,C,D}`. That collapses MCQ into a 4-way classifier
   with no domain signal at all — a regime LoRA dominates trivially with
   ~20 examples (it just learns the empirical letter prior). Phase 4 uses
   the standard **content-likelihood scoring** (lm-eval-harness `acc_norm`
   plus Holtzman-PMI), and LoRA is trained on the **option text**, not the
   letter.

2. **Wanda calibration was effectively constant in N.** The Phase 3 code
   took `train_N{n}[:256]` whenever `N ≥ 256`, and for `N < 256` padded
   from `train_unlabeled_pool[N : 256]`. Because the data splits are
   nested and the unlabeled pool order is deterministic, the union was
   **the same 256 prompts for every N**. Wanda's accuracy is therefore
   identical across N in the Phase 3 plots, which kills the whole
   crossover-vs-N analysis. Phase 4 calibrates on **exactly N labeled
   examples** (the realistic apples-to-apples setup), with a separate
   ablation arm that adds unlabeled top-up to study the asymmetry.

3. **MathQA → ARC-Challenge swap broke the N-sweep.** ARC-Challenge's
   train pool is ~1.1 k items; after reserving 1 000 for eval there was
   essentially no room for N=2000/5000, and the eval slice silently
   shrank to 200 (±0.06 95% CI). Phase 4 uses **PubMedQA + ARC-Easy +
   MedQA** as the dataset triple, all of which support N up to 5 000 with
   ≥ 500 eval examples.

The single high-level question is unchanged:

> Across a knowledge-heavy domain and a reasoning-heavy domain, how do
> `{base, Wanda, LoRA}` compare on accuracy as the number of in-domain
> examples N grows — and is the pruning advantage real (vs. a random-mask
> sparsity artefact)?

## What's in this repo

```
pilot4/
├── configs/
│   └── default.yaml         # all knobs — content-scoring + per-N Wanda calib
├── src/
│   ├── data.py              # MedQA + PubMedQA + ARC-Easy/Challenge loaders;
│   │                        # plus content-target prompt formatters
│   ├── model.py             # bf16 base model + tokenizer (unchanged)
│   ├── eval.py              # CONTENT-LIKELIHOOD scoring (acc_norm + PMI);
│   │                        # also reports legacy letter-logit score for diagnostics
│   ├── wanda.py             # Wanda; calibration size = N (with optional unlabeled top-up)
│   ├── random_mask.py       # random-mask control at matched sparsity
│   ├── lora_train.py        # LoRA fine-tune on CONTENT target (option text), not letter
│   └── utils.py             # seeding, IO, paths
├── scripts/
│   ├── run_baseline.py / run_wanda.py / run_random_mask.py / run_lora.py
│   ├── run_all.py           # orchestrator (subprocess per cell)
│   ├── aggregate.py         # collect results/ → summary.csv + .txt
│   └── analysis/            # plots
├── ANALYSIS.md              # full analysis of Phase 3 results
└── results/                 # one JSON per (method, dataset, N, seed)
```

## Design decisions, called out

These differ from Phase 3. Read them before touching anything.

1. **Scoring = content-likelihood, not letter-logit.** For each option we
   compute `log P(option_text | prompt_with_letters_removed)` and pick
   the option with the highest score. Length normalisation is in bytes
   (matches `acc_norm` in lm-eval-harness, tokenization-agnostic). We
   also compute **PMI scoring** (Holtzman et al. 2021): subtract
   `log P(option_text | "Answer:")` from each conditional log-prob.
   PMI is reported as a parallel headline metric.

   **What this means concretely**: the option letter (A/B/C/D) is never
   the prediction signal. It appears in the prompt as a label for the
   user to *read*, but it is not the token the model is asked to
   produce. This is the only way to make the comparison sensitive to
   *what the model knows about the domain* rather than *what the model's
   letter prior happens to be*.

2. **LoRA target = option text, not letter.** The training sequence is
   `prompt + " " + option_text + eos`, with the loss masked to only the
   option-text tokens (and eos). The letter is *not* part of the
   supervision signal at all. This means LoRA actually learns the
   conditional distribution over domain content, not a 4-way letter
   classifier.

3. **Wanda calibration size = N (default), or N + unlabeled top-up
   (ablation arm).** Two configs are run:
   * `wanda_strict`: calibration = the N labeled prompts only. This is
     the strict apples-to-apples version: LoRA gets N labeled examples,
     Wanda gets N prompts (no labels needed — Wanda doesn't use them).
   * `wanda_unlabeled`: calibration = N labeled prompts + top-up from
     `train_unlabeled_pool` up to a fixed `calib_target` (default 256).
     This is the asymmetric variant from Phase 3, kept for ablation.

   Both arms are run on the same grid. The strict arm is the headline.
   The unlabeled arm tells us how much of any Wanda advantage is "free"
   unlabeled data versus the selection mechanism itself.

4. **Datasets**: MedQA-USMLE-4-options (knowledge), PubMedQA-PQA-L
   (knowledge + reasoning, big unlabeled pool of PQA-U for the
   asymmetric arm), ARC-Easy (reasoning, big enough train pool for the
   full N grid). MathQA and ARC-Challenge are dropped:
   - MathQA: baseline near chance + letter-D bias.
   - ARC-Challenge: train pool too small.

5. **Model**: `meta-llama/Llama-3.1-8B-Instruct`, bf16. Same as Phase 3.

6. **Seeds**: `[11, 22, 33]`, all run on the full grid. Each cell's CI is
   reported as a bootstrap 95% CI on the seed mean.

7. **N grid**: `[20, 100, 500, 1000, 2000, 5000]`. With content scoring
   the CI per cell is ≈ ±0.03 at eval = 1000 examples (binomial), and
   the seed CI shrinks that by ~√3.

8. **Sparsity sweep**: `[0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]`
   — same as Phase 3, finer near the peak.

9. **Hardware**: ≤ 36 GB VRAM. Llama-3.1-8B in bf16 = ~16 GB weights;
   content scoring adds an extra forward pass per option but stays well
   under budget.

10. **Diagnostics built in**: every result JSON now stores
    - the prediction distribution over correct/incorrect by **letter
      position** (so a Phase-3-style "predict-letter-C-for-everything"
      collapse is detectable from the JSON without re-scoring),
    - the **legacy letter-logit score** alongside the headline content
      score, so we can quantify how much the old setup was leaking
      letter-prior information,
    - per-option byte length (longer-option bias is a known content-
      scoring failure mode — `acc_norm` already mitigates it; reporting
      raw `acc` alongside lets us verify).

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
huggingface-cli login         # Llama-3.1 is gated
export HF_HOME=/path/to/cache # recommended

# Smoke-test
python scripts/run_baseline.py    --dataset medqa --seed 11
python scripts/run_wanda.py       --dataset medqa --seed 11 --n 100
python scripts/run_lora.py        --dataset medqa --seed 11 --n 100
python scripts/aggregate.py

# Full grid (subprocess per cell so memory is released between runs)
python scripts/run_all.py --skip-existing
python scripts/aggregate.py
python scripts/analysis/run_all_plots.py
```

## What success looks like

The Phase 3 plot showed LoRA winning at N=20 already and Wanda flat
across N. Phase 4 success is **either** of two outcomes — both publishable:

1. **Crossover confirmed.** With content scoring + per-N Wanda
   calibration, Wanda matches or beats LoRA in the low-N regime
   (N ∈ {20, 100}), LoRA pulls ahead from N ≥ 500. This validates the
   research-plan hypothesis.

2. **Crossover refuted but mechanism explained.** Wanda still under-
   performs LoRA at low N even with content scoring. In that case the
   analysis from Phase 3 + Phase 4 isolates the failure mode (e.g.
   Wanda's per-row mask is not domain-conditioned enough; the original
   pre-trained subnetwork is already approximately optimal for these
   domains), and the next step is the deeper "per-domain familiarity"
   diagnostic from the research plan.

Either way the result is informative. The Phase 3 result was not —
because it was measuring the wrong thing.
