"""
Content-likelihood MCQ scoring with PMI and full diagnostics.

Why a rewrite vs Phase 3 eval.py
---------------------------------
Phase 3 scored MCQ by reading the next-token logits at the end of
"...\\nAnswer:" and softmaxing over the four letter tokens {A,B,C,D}.
The option *text* never participated in the prediction — only the letter
did. This collapses MCQ into a 4-way classifier over the letter prior:

  - Base models have a non-uniform letter prior. Llama-3.1-8B-Instruct on
    MedQA picks D 38% of the time. Phase 3 added an empty-context letter
    debias, which only corrects the *unconditional* prior, not the
    conditional prior — D is still over-predicted by ~13 pp.
  - LoRA trained on letter targets becomes a letter-prior calibrator: it
    barely needs the question, just needs to learn the empirical class
    balance. That's why LoRA at N=20 already gets +2pp over baseline on
    MedQA — it's fitting the prior, not learning medicine.

The fix is the lm-eval-harness / Holtzman setup: score each option by
the log-probability of its *text*, conditioned on the question. Three
metrics are reported in every run JSON:

  acc           : argmax of sum log P(option_text_tokens | prompt)
  acc_norm      : same, but normalised by the option text byte length
                  (tokenization-agnostic length penalty — the harness default)
  acc_pmi       : argmax of  log P(option | prompt) - log P(option | "Answer:")
                  (Holtzman et al. 2021 — domain conditional PMI)
  legacy_letter_acc :
                  Phase 3's letter-logit scorer, kept as a diagnostic so we
                  can quantify the gap between letter-mode and content-mode.

The "headline" metric is `acc_norm`. PMI is the strongest controlled-for
metric. `acc` is reported for completeness. The legacy letter-logit
number lets us trace how much of any v3-vs-v4 delta is the scorer change
versus the LoRA-target change versus the calibration change.

Result schema additions (vs Phase 3):
  - `accuracy`                  = acc_norm (renamed for backwards-compat plots)
  - `acc_raw`, `acc_norm`, `acc_pmi`, `legacy_letter_acc`
  - `pred_dist_by_method` : {acc_raw: [...], acc_norm: [...], ...}
                            per-method prediction histograms over option index,
                            so the "collapse to one letter" failure mode is
                            detectable from the JSON alone.
  - `option_byte_lengths_mean`, `option_byte_lengths_std`
                            : sanity-check for content-scoring length bias.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Dict, List, Sequence, Optional

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .data import MCQExample, format_prompt_no_options, format_full_prompt


_LETTERS = ["A", "B", "C", "D", "E"]


# ---------------------------------------------------------------------------
# Tokenization helpers
# ---------------------------------------------------------------------------

def _letter_token_ids(tokenizer, n_options: int) -> List[int]:
    """Return the single-token id for each option letter (space-prefixed)."""
    ids: List[int] = []
    for letter in _LETTERS[:n_options]:
        toks = tokenizer(" " + letter, add_special_tokens=False)["input_ids"]
        if len(toks) == 1:
            ids.append(toks[0]); continue
        toks_bare = tokenizer(letter, add_special_tokens=False)["input_ids"]
        if len(toks_bare) == 1:
            ids.append(toks_bare[0]); continue
        ids.append(toks[0])
    return ids


@torch.no_grad()
def _seq_logprob(model, tokenizer, prompt: str, continuation: str,
                 device: str) -> tuple[float, int]:
    """
    Returns (sum_log_p, n_continuation_tokens) where sum_log_p is
        sum_{t in continuation} log P(token_t | prompt + tokens[:t-1])
    Computed in a single forward pass over (prompt + continuation).
    """
    prompt_ids = tokenizer(prompt, add_special_tokens=True,
                           return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False,
                         return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prompt_ids, cont_ids], dim=1)

    # logits at position t predict token at position t+1.
    # We need the logits at positions [len(prompt)-1, ..., len(full)-2] to
    # score the continuation tokens at positions [len(prompt), ..., len(full)-1].
    logits = model(full_ids).logits[0]            # [T, V]
    logp = F.log_softmax(logits.float(), dim=-1)
    P, C = prompt_ids.shape[1], cont_ids.shape[1]
    # rows P-1 .. P+C-2 predict cont tokens 0 .. C-1
    cont_token_ids = full_ids[0, P : P + C]
    sel = logp[P - 1 : P - 1 + C, :].gather(1, cont_token_ids.unsqueeze(1)).squeeze(1)
    return float(sel.sum().item()), int(C)


# ---------------------------------------------------------------------------
# Per-example scoring
# ---------------------------------------------------------------------------

@dataclass
class PerExampleScore:
    qid: str
    correct_idx: int

    # Raw per-option scores under each scoring mode.
    option_logp_sum: List[float]          # sum log P(opt | prompt)
    option_n_tokens: List[int]            # token count per option
    option_byte_len: List[int]            # byte count per option
    option_logp_unconditional: List[float]  # sum log P(opt | "Answer:")
    option_letter_logp: List[float]       # letter logit logp under prompt (debiased)

    # Per-mode predictions.
    pred_raw: int
    pred_norm: int
    pred_pmi: int
    pred_letter: int

    # Margin under acc_norm (the headline).
    margin_norm: float


def _score_one(
    model, tokenizer, ex: MCQExample, dataset: str, device: str,
    letter_ids: List[int],
    unconditional_prefix: str,
    empty_letter_prior_logp: Optional[np.ndarray],
) -> PerExampleScore:
    """Score one MCQ example under all four scoring modes."""
    # ----- Content prompt: question + options listed for the reader, but
    #       the continuation IS the option text (not the letter). -----
    prompt = format_full_prompt(ex, dataset)
    K = len(ex.options)

    logp_sum: List[float] = []
    n_toks: List[int] = []
    byte_lens: List[int] = []
    logp_uncond: List[float] = []

    for opt_text in ex.options:
        # Conditional likelihood: " " + option_text  (leading space so the
        # tokenizer matches how the option would appear after "Answer:").
        s, n = _seq_logprob(model, tokenizer, prompt, " " + opt_text, device)
        logp_sum.append(s)
        n_toks.append(n)
        byte_lens.append(len(opt_text.encode("utf-8")))

        # Unconditional likelihood for PMI: under a generic "Answer:" prefix.
        s_u, _ = _seq_logprob(model, tokenizer, unconditional_prefix,
                              " " + opt_text, device)
        logp_uncond.append(s_u)

    # Legacy letter scoring (Phase 3 mode) — same prompt, but read letter logits.
    legacy_prompt = format_full_prompt(ex, dataset)
    input_ids = tokenizer(legacy_prompt, return_tensors="pt",
                          add_special_tokens=True).input_ids.to(device)
    with torch.no_grad():
        legacy_logits = model(input_ids).logits[0, -1, :].float()
    letter_logits = legacy_logits[torch.tensor(letter_ids[:K], device=device)]
    letter_logp = F.log_softmax(letter_logits, dim=0).cpu().numpy()
    if empty_letter_prior_logp is not None:
        letter_logp = letter_logp - empty_letter_prior_logp[:K]
        letter_logp = letter_logp - np.logaddexp.reduce(letter_logp)
    letter_logp_list = [float(x) for x in letter_logp.tolist()]

    # ----- Predictions per scoring mode -----
    # acc_raw : argmax sum log p
    pred_raw = int(np.argmax(logp_sum))
    # acc_norm: argmax (sum log p / byte_len)
    norm_scores = [s / max(b, 1) for s, b in zip(logp_sum, byte_lens)]
    pred_norm = int(np.argmax(norm_scores))
    # acc_pmi : argmax (sum log p - sum log p uncond)
    pmi_scores = [s - u for s, u in zip(logp_sum, logp_uncond)]
    pred_pmi = int(np.argmax(pmi_scores))
    # legacy letter
    pred_letter = int(np.argmax(letter_logp_list))

    # Margin under headline (acc_norm).
    correct = ex.answer_idx
    wrong_max = max(s for i, s in enumerate(norm_scores) if i != correct)
    margin = float(norm_scores[correct] - wrong_max)

    return PerExampleScore(
        qid=ex.qid,
        correct_idx=correct,
        option_logp_sum=[float(x) for x in logp_sum],
        option_n_tokens=n_toks,
        option_byte_len=byte_lens,
        option_logp_unconditional=[float(x) for x in logp_uncond],
        option_letter_logp=letter_logp_list,
        pred_raw=pred_raw,
        pred_norm=pred_norm,
        pred_pmi=pred_pmi,
        pred_letter=pred_letter,
        margin_norm=margin,
    )


# ---------------------------------------------------------------------------
# Letter prior (empty context) — used only by the legacy letter-logit metric
# ---------------------------------------------------------------------------

@torch.no_grad()
def _empty_letter_prior(model, tokenizer, dataset: str, n_options: int,
                        letter_ids: List[int], device: str) -> np.ndarray:
    from .data import format_empty_prompt
    prompt = format_empty_prompt(dataset, n_options)
    input_ids = tokenizer(prompt, return_tensors="pt",
                          add_special_tokens=True).input_ids.to(device)
    logits = model(input_ids).logits[0, -1, :].float()
    letter_logits = logits[torch.tensor(letter_ids[:n_options], device=device)]
    return F.log_softmax(letter_logits, dim=0).cpu().numpy()


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

def evaluate(
    model,
    tokenizer,
    examples: Sequence[MCQExample],
    dataset: str,
    device: str = "cuda",
    desc: str = "eval",
    report_all: bool = True,
) -> Dict:
    """
    Run the full multi-mode scorer over `examples` and return a result dict.
    Backwards-compatible result keys (`accuracy`, `mean_margin`, `per_example`,
    `n_examples`) are present; new keys are additive.
    """
    model.eval()
    n_options = max(len(ex.options) for ex in examples)
    letter_ids = _letter_token_ids(tokenizer, n_options)

    # The PMI "unconditional" prefix is dataset-specific: it mirrors the
    # full prompt's *trailing* section ("Answer:") without any of the
    # question content. This is exactly Holtzman et al.'s "domain-conditional
    # PMI" — the prefix carries the format but no information about which
    # option is correct.
    unconditional_prefix = "Answer:"

    # Empty-context letter prior is only used for the legacy letter metric.
    empty_letter_prior = _empty_letter_prior(
        model, tokenizer, dataset, n_options, letter_ids, device)

    per: List[PerExampleScore] = []
    for ex in tqdm(examples, desc=desc):
        per.append(_score_one(
            model, tokenizer, ex, dataset, device,
            letter_ids=letter_ids,
            unconditional_prefix=unconditional_prefix,
            empty_letter_prior_logp=empty_letter_prior,
        ))

    correct = np.array([p.correct_idx for p in per])

    pred_raw = np.array([p.pred_raw for p in per])
    pred_norm = np.array([p.pred_norm for p in per])
    pred_pmi = np.array([p.pred_pmi for p in per])
    pred_letter = np.array([p.pred_letter for p in per])

    acc_raw = float((pred_raw == correct).mean())
    acc_norm = float((pred_norm == correct).mean())
    acc_pmi = float((pred_pmi == correct).mean())
    legacy_letter_acc = float((pred_letter == correct).mean())

    margins = np.array([p.margin_norm for p in per])
    mean_margin = float(margins.mean())

    # ECE / Brier under acc_norm probabilities.
    K = n_options
    norm_scores = np.full((len(per), K), -1e9, dtype=np.float64)
    for i, p in enumerate(per):
        ns = [s / max(b, 1) for s, b in zip(p.option_logp_sum, p.option_byte_len)]
        norm_scores[i, : len(ns)] = ns
    probs = _stable_softmax(norm_scores)
    one_hot = np.eye(K)[correct]
    brier = float(((probs - one_hot) ** 2).sum(axis=1).mean())
    ece = float(_ece(probs, correct, n_bins=10))

    # Prediction-distribution diagnostics for every method.
    def _hist(arr, K):
        h, _ = np.histogram(arr, bins=np.arange(K + 1) - 0.5)
        return h.tolist()
    pred_dist_by_method = {
        "acc_raw":    _hist(pred_raw, K),
        "acc_norm":   _hist(pred_norm, K),
        "acc_pmi":    _hist(pred_pmi, K),
        "letter":     _hist(pred_letter, K),
        "correct":    _hist(correct, K),
    }

    # Length-bias diagnostic.
    byte_lens = np.array([p.option_byte_len for p in per], dtype=np.float64)
    correct_byte = byte_lens[np.arange(len(per)), correct]
    other_byte = byte_lens.sum(1) - correct_byte
    other_byte = other_byte / max(K - 1, 1)
    length_bias_pp = float((correct_byte - other_byte).mean())

    out = {
        "n_examples": len(per),
        "n_options": n_options,
        # Backwards-compat: `accuracy` is the headline (acc_norm).
        "accuracy": acc_norm,
        "mean_margin": mean_margin,
        # All four scoring modes for cross-method comparison.
        "acc_raw": acc_raw,
        "acc_norm": acc_norm,
        "acc_pmi": acc_pmi,
        "legacy_letter_acc": legacy_letter_acc,
        # Diagnostics.
        "pred_dist_by_method": pred_dist_by_method,
        "brier": brier,
        "ece": ece,
        "length_bias_pp_correct_minus_others": length_bias_pp,
        "scoring": "content_lennorm_headline",
        "per_example": [asdict(p) for p in per] if report_all else [],
    }
    return out


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stable_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def _ece(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == correct).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.sum() == 0:
            continue
        bin_acc = acc[mask].mean()
        bin_conf = conf[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)
