"""
Dataset loading + deterministic, nested training subsets, + new prompt
formatters that support the content-likelihood scorer.

Critical invariants (unchanged from earlier pilots):
  - The SAME evaluation slice is used across (method, N, seed).
  - N-subsets are NESTED.
  - Subsets are stratified by correct-answer letter.

CHANGES vs Phase 3 src/data.py
==============================
* Added PubMedQA loader (pqa_labeled + pqa_unlabeled). Replaces ARC-Challenge
  as the second knowledge-heavy dataset and provides a large unlabeled pool
  for the wanda_unlabeled ablation arm.
* Added ARC-Easy loader. Bigger than ARC-Challenge (~2.3k train), supports the
  full N grid.
* NEW prompt formatters:
    - format_full_prompt          : full MCQ format used by both training and
                                    evaluation (question + lettered options +
                                    "Answer:"). The letter is a *label* the
                                    model can see; it is no longer the
                                    prediction target.
    - format_prompt_no_options    : question + "Answer:" only, no options.
                                    (kept for any analysis that wants it)
    - format_empty_prompt         : empty MCQ template for letter-prior debias
                                    (only used by the legacy letter-logit
                                    diagnostic in eval.py)
    - format_train_content_target : returns (prompt, continuation) for the
                                    LoRA loss. The continuation is the option
                                    *text*, not the letter.
    - format_question_only        : domain-headed question stem only — used by
                                    Wanda calibration.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
from datasets import load_dataset


# ---- Common record type ---------------------------------------------------

@dataclass
class MCQExample:
    qid: str
    question: str
    options: List[str]          # ordered list, length == n_options
    answer_idx: int             # index of correct option
    meta: Dict


# ---- Dataset-specific parsers --------------------------------------------

def _load_medqa() -> List[MCQExample]:
    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split="train")
    letters = ["A", "B", "C", "D"]
    out: List[MCQExample] = []
    for i, row in enumerate(ds):
        opts = [row["options"][L] for L in letters]
        ans = letters.index(row["answer_idx"])
        out.append(MCQExample(
            qid=f"medqa-{i}",
            question=row["question"].strip(),
            options=opts,
            answer_idx=ans,
            meta={"meta_info": row.get("meta_info", "")},
        ))
    return out


def _load_pubmedqa_labeled() -> List[MCQExample]:
    """PubMedQA PQA-L: 1k expert-labelled biomedical questions, 3 options
    (yes/no/maybe). The 'context' field is the abstract; we include it in the
    question so the task is the real PubMedQA reading-comp task, not a trivia
    quiz."""
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    options = ["yes", "no", "maybe"]
    out: List[MCQExample] = []
    for i, row in enumerate(ds):
        ctx = row["context"]
        # context is a dict of {labels: [...], contexts: [...]}; concatenate.
        if isinstance(ctx, dict):
            ctx_text = " ".join(ctx.get("contexts", []))
        else:
            ctx_text = str(ctx)
        question = f"{ctx_text}\nQuestion: {row['question'].strip()}"
        ans = options.index(row["final_decision"].strip().lower())
        out.append(MCQExample(
            qid=f"pubmedqa-{row.get('pubid', i)}",
            question=question,
            options=options,
            answer_idx=ans,
            meta={"long_answer": row.get("long_answer", "")},
        ))
    return out


def _load_pubmedqa_unlabeled() -> List[MCQExample]:
    """PubMedQA PQA-U: 211k unlabeled. Used only for the wanda_unlabeled
    calibration arm. We assign answer_idx = 0 (a placeholder — never used,
    since these examples are never in `eval` or `train_N`)."""
    ds = load_dataset("qiaojin/PubMedQA", "pqa_unlabeled", split="train")
    options = ["yes", "no", "maybe"]
    out: List[MCQExample] = []
    # Cap at 20k to keep load time bounded; the calibration ablation never
    # needs more than calib_target = 256.
    cap = min(len(ds), 20_000)
    for i in range(cap):
        row = ds[i]
        ctx = row.get("context", "")
        if isinstance(ctx, dict):
            ctx_text = " ".join(ctx.get("contexts", []))
        else:
            ctx_text = str(ctx)
        question = f"{ctx_text}\nQuestion: {row['question'].strip()}"
        out.append(MCQExample(
            qid=f"pubmedqaU-{row.get('pubid', i)}",
            question=question,
            options=options,
            answer_idx=0,           # placeholder; this pool is for calibration only
            meta={"unlabeled": True},
        ))
    return out


def _load_arc_easy() -> List[MCQExample]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="train")
    out: List[MCQExample] = []
    for i, row in enumerate(ds):
        texts = row["choices"]["text"]
        labels = row["choices"]["label"]
        if len(texts) != 4 or len(labels) != 4:
            continue
        ans_key = row["answerKey"].strip()
        if ans_key not in labels:
            continue
        ans = labels.index(ans_key)
        out.append(MCQExample(
            qid=f"arc_easy-{row['id']}",
            question=row["question"].strip(),
            options=[t.strip() for t in texts],
            answer_idx=ans,
            meta={},
        ))
    return out


# Legacy loaders kept for backwards-compat with old configs.
def _parse_mathqa_options(s: str) -> List[str]:
    parts = re.split(r"\s*[a-e]\s*\)\s*", s)
    return [p.strip().rstrip(",").strip() for p in parts if p.strip()]


def _load_mathqa() -> List[MCQExample]:
    ds = load_dataset("allenai/math_qa", split="train",
                      revision="refs/convert/parquet")
    letters = ["a", "b", "c", "d", "e"]
    out: List[MCQExample] = []
    for i, row in enumerate(ds):
        opts = _parse_mathqa_options(row["options"])
        if len(opts) != 5:
            continue
        ans_letter = row["correct"].strip().lower()
        if ans_letter not in letters:
            continue
        ans = letters.index(ans_letter)
        out.append(MCQExample(
            qid=f"mathqa-{i}", question=row["Problem"].strip(),
            options=opts, answer_idx=ans, meta={"category": row.get("category", "")},
        ))
    return out


def _load_arc_challenge() -> List[MCQExample]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
    out: List[MCQExample] = []
    for i, row in enumerate(ds):
        texts = row["choices"]["text"]
        labels = row["choices"]["label"]
        if len(texts) != 4 or len(labels) != 4:
            continue
        ans_key = row["answerKey"].strip()
        if ans_key not in labels:
            continue
        ans = labels.index(ans_key)
        out.append(MCQExample(
            qid=f"arc-{row['id']}", question=row["question"].strip(),
            options=[t.strip() for t in texts], answer_idx=ans, meta={},
        ))
    return out


_LOADERS = {
    "medqa": _load_medqa,
    "pubmedqa": _load_pubmedqa_labeled,
    "arc_easy": _load_arc_easy,
    # Legacy / compat.
    "mathqa": _load_mathqa,
    "arc_challenge": _load_arc_challenge,
}

_UNLABELED_LOADERS = {
    "pubmedqa": _load_pubmedqa_unlabeled,
}


def load_pool(dataset: str) -> List[MCQExample]:
    if dataset not in _LOADERS:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {list(_LOADERS)}.")
    return _LOADERS[dataset]()


def load_unlabeled_pool(dataset: str) -> List[MCQExample]:
    """Return the dataset's *external* unlabeled pool (used by the
    wanda_unlabeled arm). If the dataset has no separate unlabeled split,
    return an empty list — the caller will fall back to the labeled pool's
    train_unlabeled_pool slice."""
    if dataset in _UNLABELED_LOADERS:
        return _UNLABELED_LOADERS[dataset]()
    return []


# ---- Splits ---------------------------------------------------------------

def _stratified_indices(labels: Sequence[int],
                        rng: np.random.Generator) -> np.ndarray:
    by_label: Dict[int, List[int]] = {}
    for i, y in enumerate(labels):
        by_label.setdefault(int(y), []).append(i)
    for y in by_label:
        rng.shuffle(by_label[y])
    out: List[int] = []
    cursors = {y: 0 for y in by_label}
    keys = sorted(by_label.keys())
    while True:
        added = False
        for y in keys:
            c = cursors[y]
            if c < len(by_label[y]):
                out.append(by_label[y][c])
                cursors[y] = c + 1
                added = True
        if not added:
            break
    return np.asarray(out, dtype=np.int64)


def make_splits(
    pool: List[MCQExample],
    seed: int,
    eval_test_size: int,
    n_values: Sequence[int],
) -> Dict[str, List[MCQExample]]:
    rng = np.random.default_rng(seed)
    labels = [ex.answer_idx for ex in pool]
    order = _stratified_indices(labels, rng)

    max_n = max(n_values)
    if len(pool) < eval_test_size + max_n:
        eval_test_size = max(200, len(pool) - max_n)
        if len(pool) < eval_test_size + max_n:
            usable = max(0, len(pool) - eval_test_size)
            n_values = [n for n in n_values if n <= usable]

    eval_idx = order[:eval_test_size].tolist()
    rest = order[eval_test_size:].tolist()
    assert len(rest) >= max(n_values, default=0), (
        f"Pool too small: {len(pool)} examples, "
        f"need {eval_test_size + max(n_values, default=0)}.")

    splits: Dict[str, List[MCQExample]] = {
        "eval": [pool[i] for i in eval_idx],
        "train_unlabeled_pool": [pool[i] for i in rest],
        "_actual_eval_size": eval_test_size,
        "_n_values_used": list(n_values),
    }
    for n in n_values:
        splits[f"train_N{n}"] = [pool[i] for i in rest[:n]]
    return splits


# ---- Prompting ------------------------------------------------------------

def _dataset_header(dataset: str) -> str:
    if dataset == "medqa":
        return ("The following is a multiple-choice question from a US "
                "medical licensing exam.\nChoose the single best answer.")
    if dataset == "pubmedqa":
        return ("The following is a research question about a biomedical "
                "abstract. Answer 'yes', 'no', or 'maybe'.")
    if dataset == "arc_easy":
        return ("The following is a multiple-choice grade-school science "
                "question.\nChoose the single best answer.")
    if dataset == "arc_challenge":
        return ("The following is a multiple-choice grade-school science "
                "question.\nChoose the single best answer.")
    if dataset == "mathqa":
        return ("The following is a multiple-choice math word problem.\n"
                "Choose the single best answer.")
    return "Multiple-choice question. Choose the single best answer."


def format_full_prompt(ex: MCQExample, dataset: str) -> str:
    """The MCQ prompt the model conditions on at scoring time.

    Includes the question and the lettered option list — the letter is shown
    to the model as a *label*, but at scoring time the model is asked for the
    next-token distribution over the option text (not the letter)."""
    letters = ["A", "B", "C", "D", "E"][: len(ex.options)]
    lines = [_dataset_header(dataset), "", f"Question: {ex.question}", ""]
    for L, opt in zip(letters, ex.options):
        lines.append(f"{L}. {opt}")
    lines.append("")
    lines.append("Answer:")
    return "\n".join(lines)


def format_prompt_no_options(ex: MCQExample, dataset: str) -> str:
    """Question + 'Answer:' with NO option list. Not used by the main scorer
    (we keep the options visible to be fair to all methods); kept for any
    analysis that wants to compare 'options-shown' vs 'options-hidden'."""
    return f"{_dataset_header(dataset)}\n\nQuestion: {ex.question}\n\nAnswer:"


def format_empty_prompt(dataset: str, n_options: int) -> str:
    """Used ONLY by the legacy letter-logit diagnostic in eval.py (empty-
    context letter prior). Mirrors format_full_prompt with blanks."""
    letters = ["A", "B", "C", "D", "E"][: n_options]
    lines = [_dataset_header(dataset), "", "Question: ", ""]
    for L in letters:
        lines.append(f"{L}. ")
    lines.append("")
    lines.append("Answer:")
    return "\n".join(lines)


def format_train_content_target(ex: MCQExample, dataset: str) -> Tuple[str, str]:
    """Return (prompt, continuation) for content-target LoRA training.

    The prompt is identical to the scoring-time prompt. The continuation is
    the *option text* of the correct option (with a leading space), NOT the
    letter. This makes the supervised signal "what answer text is correct
    given this question" rather than "which letter is correct".
    """
    prompt = format_full_prompt(ex, dataset)
    continuation = " " + ex.options[ex.answer_idx]
    return prompt, continuation


def format_question_only(ex: MCQExample, dataset: str) -> str:
    """Used by Wanda activation calibration. Domain header + question stem.
    No option list and no 'Answer:' tag — pure domain text."""
    if dataset == "medqa":
        header = "A clinical case from the US medical licensing exam:"
    elif dataset == "pubmedqa":
        header = "A biomedical research question:"
    elif dataset in ("arc_easy", "arc_challenge"):
        header = "A grade-school science question:"
    elif dataset == "mathqa":
        header = "A word problem:"
    else:
        header = "Question:"
    return f"{header}\n{ex.question}"