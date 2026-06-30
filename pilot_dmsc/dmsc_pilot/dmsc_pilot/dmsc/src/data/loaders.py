"""Dataset loaders for the pilot.

Design constraints (Branch B fairness):
* All four domains MUST produce the *same number of training sequences* and the
  *same sequence length budget*, so the per-method optimization budget is
  identical (see ``configs/finetuning/*`` and §4 of the methodology audit).
* For QA/code datasets we mask the *prompt* span out of the loss; only the
  answer / code span contributes to cross-entropy. The validation loss
  reported in Branch B is therefore directly comparable across domains as
  "average bits per answer token", not "average bits per prompt token".

Each domain produces a :class:`DomainSplit` that exposes ``train`` and ``val``
iterables of tokenized examples with a per-token ``loss_mask``.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np

# We import torch/datasets lazily so unit tests that only exercise pure-Python
# code (e.g. dedup, leakage audit) don't need the full ML stack.


@dataclass
class TokenizedExample:
    input_ids: List[int]
    loss_mask: List[int]              # 1 = token contributes to loss, 0 = masked (prompt / pad)
    attention_mask: List[int]         # 1 = real token, 0 = pad
    meta: Dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.input_ids)


@dataclass
class DomainSplit:
    domain_id: str
    train: List[TokenizedExample]
    val: List[TokenizedExample]
    seq_len: int
    n_train_unique: int               # for upsampled domains (e.g. code/SMILES)
    notes: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(s: str) -> str:
    return _HTML_TAG_RE.sub("", s)


def _hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _dedupe(rows: Sequence[str]) -> List[int]:
    """Return the indices of `rows` to KEEP after exact-string dedup."""
    seen: set[str] = set()
    keep: List[int] = []
    for i, r in enumerate(rows):
        h = _hash(r)
        if h in seen:
            continue
        seen.add(h)
        keep.append(i)
    return keep


def _tokenize_completion(
    tokenizer,
    prompt: str,
    answer: str,
    seq_len: int,
    truncation_strategy: str = "keep_answer",
) -> TokenizedExample:
    """Tokenize a (prompt, answer) pair into a single sequence with a loss mask
    that is 0 on the prompt and 1 on the answer.

    truncation_strategy:
        - "keep_answer": if total length > seq_len, truncate the PROMPT from
          the left (oldest context drops first). The answer is never
          truncated; if the answer alone is longer than seq_len we drop the
          example.
    """
    if prompt is None:
        prompt = ""
    if answer is None:
        answer = ""

    p_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    a_ids = tokenizer(answer, add_special_tokens=False).input_ids

    # Append EOS to the answer so the model learns to stop.
    if getattr(tokenizer, "eos_token_id", None) is not None:
        a_ids = a_ids + [tokenizer.eos_token_id]

    if len(a_ids) >= seq_len:
        # Answer alone overflows — drop by returning empty input_ids; caller filters these
        return TokenizedExample(input_ids=[], loss_mask=[], attention_mask=[])

    budget_for_prompt = seq_len - len(a_ids)
    if truncation_strategy == "keep_answer" and len(p_ids) > budget_for_prompt:
        p_ids = p_ids[-budget_for_prompt:]    # left-truncate prompt
    elif len(p_ids) > budget_for_prompt:
        p_ids = p_ids[:budget_for_prompt]

    input_ids = p_ids + a_ids
    loss_mask = [0] * len(p_ids) + [1] * len(a_ids)
    attention_mask = [1] * len(input_ids)

    # Right-pad with the pad token if shorter
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pad_len = seq_len - len(input_ids)
    if pad_len > 0:
        input_ids = input_ids + [pad_id] * pad_len
        loss_mask = loss_mask + [0] * pad_len
        attention_mask = attention_mask + [0] * pad_len

    return TokenizedExample(
        input_ids=input_ids,
        loss_mask=loss_mask,
        attention_mask=attention_mask,
    )


def _tokenize_lm(tokenizer, text: str, seq_len: int) -> TokenizedExample:
    """Tokenize free-form text as a causal-LM sequence. The full sequence
    contributes to loss (loss_mask = attention_mask after the first token)."""
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if getattr(tokenizer, "eos_token_id", None) is not None:
        ids = ids + [tokenizer.eos_token_id]
    ids = ids[:seq_len]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pad_len = seq_len - len(ids)
    attn = [1] * len(ids) + [0] * pad_len
    loss = list(attn)                            # full LM loss on real tokens
    ids = ids + [pad_id] * pad_len
    return TokenizedExample(input_ids=ids, loss_mask=loss, attention_mask=attn)


def _upsample_with_replacement(items: List, n: int, rng: np.random.Generator) -> List:
    if len(items) == 0:
        return []
    if n <= len(items):
        idx = rng.choice(len(items), size=n, replace=False)
    else:
        idx = rng.choice(len(items), size=n, replace=True)
    return [items[i] for i in idx]


# ---------------------------------------------------------------------------
# Base corpus loader (for Branch A: Pile validation sample)
# ---------------------------------------------------------------------------

def load_base_corpus(cfg, tokenizer, seed: int = 0) -> List[TokenizedExample]:
    """Load a sample of base-distribution (Pile validation) sequences for
    constructing the pretrained activation basis. Strictly held-out from any
    domain training set."""
    from datasets import load_dataset

    n = int(cfg.n_sequences)
    seq_len = int(cfg.seq_len)
    text_col = cfg.text_column
    ds = load_dataset(
        cfg.hf_dataset,
        split=cfg.split,
        revision=cfg.get("revision", "main"),
        streaming=True,
    )

    rng = np.random.default_rng(seed)
    out: List[TokenizedExample] = []
    # Streaming + reservoir-style: just take the first n non-trivial rows.
    for row in ds:
        text = row.get(text_col, "")
        if not isinstance(text, str) or len(text) < 64:
            continue
        ex = _tokenize_lm(tokenizer, text, seq_len)
        if sum(ex.attention_mask) >= 32:        # skip near-empty
            out.append(ex)
        if len(out) >= n:
            break
    return out


# ---------------------------------------------------------------------------
# Per-domain loaders
# ---------------------------------------------------------------------------

def _load_news(cfg, tokenizer, seed: int) -> DomainSplit:
    from datasets import load_dataset

    ds_train = load_dataset(cfg.hf_dataset, cfg.hf_config, split=cfg.train_split, revision=cfg.get("revision", "main"))
    ds_val = load_dataset(cfg.hf_dataset, cfg.hf_config, split=cfg.val_split, revision=cfg.get("revision", "main"))
    text_col = cfg.text_column

    def collect(rows, n_keep, do_dedupe=True):
        texts = [r[text_col] for r in rows]
        if cfg.preprocessing.get("strip_html", False):
            texts = [_strip_html(t) for t in texts]
        if do_dedupe and cfg.preprocessing.get("deduplicate", True):
            keep = _dedupe(texts)
            texts = [texts[i] for i in keep]
        min_chars = int(cfg.preprocessing.get("min_chars", 0))
        texts = [t for t in texts if len(t) >= min_chars]
        rng = np.random.default_rng(seed)
        if len(texts) > n_keep:
            idx = rng.choice(len(texts), size=n_keep, replace=False)
            texts = [texts[i] for i in idx]
        return texts

    n_train = int(cfg.n_train_sequences)
    n_val = int(cfg.n_val_sequences)
    seq_len = int(cfg.seq_len)

    train_texts = collect(ds_train, n_train)
    val_texts = collect(ds_val, n_val)

    # Cross-split contamination guard
    train_hashes = {_hash(t) for t in train_texts}
    val_texts = [t for t in val_texts if _hash(t) not in train_hashes]

    train = [_tokenize_lm(tokenizer, t, seq_len) for t in train_texts]
    val = [_tokenize_lm(tokenizer, t, seq_len) for t in val_texts]
    train = [e for e in train if sum(e.attention_mask) >= 32]
    val = [e for e in val if sum(e.attention_mask) >= 32]
    return DomainSplit(
        domain_id=cfg.id,
        train=train, val=val, seq_len=seq_len,
        n_train_unique=len(train_texts),
        notes="cnn_dailymail full-article LM target",
    )


def _load_pubmedqa(cfg, tokenizer, seed: int) -> DomainSplit:
    from datasets import load_dataset
    ds = load_dataset(cfg.hf_dataset, cfg.hf_config, revision=cfg.get("revision", "main"))
    train_rows = list(ds[cfg.train_split])
    val_rows = list(ds[cfg.val_split])

    qfield = cfg.fields["question"]
    cfield = cfg.fields["context"]
    afield = cfield_long = cfg.fields["long_answer"]
    ctx_join = cfg.get("context_join", "\n\n")
    template = cfg.prompt_template
    seq_len = int(cfg.seq_len)
    loss_on_prompt = bool(cfg.truncation.get("loss_on_prompt", False))

    def row_to_pair(r):
        q = r[qfield]
        c = r[cfield]
        if isinstance(c, list):
            c = ctx_join.join([str(x) for x in c])
        a = r[afield]
        if cfg.preprocessing.get("drop_if_long_answer_in_context", False) and isinstance(a, str) and a.strip() in (c or ""):
            return None
        # Build prompt with answer kept separate so we can mask it
        prefix = template.split("{long_answer}")[0].format(question=q, context=c, long_answer="")
        # Some templates include trailing whitespace before {long_answer}; keep that in the prefix.
        return prefix, a

    train_pairs = [p for p in (row_to_pair(r) for r in train_rows) if p is not None]
    val_pairs = [p for p in (row_to_pair(r) for r in val_rows) if p is not None]

    if cfg.preprocessing.get("deduplicate", True):
        keep = _dedupe([p + "|" + a for (p, a) in train_pairs])
        train_pairs = [train_pairs[i] for i in keep]

    # Cross-split contamination guard on (prompt, answer)
    val_keys = {_hash(p + "|" + a) for (p, a) in val_pairs}
    train_pairs = [(p, a) for (p, a) in train_pairs if _hash(p + "|" + a) not in val_keys]

    rng = np.random.default_rng(seed)
    n_train = int(cfg.n_train_sequences)
    n_val = int(cfg.n_val_sequences)
    if len(train_pairs) > n_train:
        idx = rng.choice(len(train_pairs), size=n_train, replace=False)
        train_pairs = [train_pairs[i] for i in idx]
    if len(val_pairs) > n_val:
        idx = rng.choice(len(val_pairs), size=n_val, replace=False)
        val_pairs = [val_pairs[i] for i in idx]

    n_unique_train = len(train_pairs)
    if len(train_pairs) < n_train:
        train_pairs = _upsample_with_replacement(train_pairs, n_train, rng)

    def tokenize_pair(p, a):
        return _tokenize_completion(tokenizer, p, a, seq_len, "keep_answer" if not loss_on_prompt else "keep_answer")

    train = [tokenize_pair(*p) for p in train_pairs]
    val = [tokenize_pair(*p) for p in val_pairs]
    train = [e for e in train if len(e.input_ids) > 0]
    val = [e for e in val if len(e.input_ids) > 0]
    return DomainSplit(
        domain_id=cfg.id,
        train=train, val=val, seq_len=seq_len,
        n_train_unique=n_unique_train,
        notes="PubMedQA reformulated as free-form long-answer completion (no A/B/C/D letters; prompt is masked from loss).",
    )


def _load_code(cfg, tokenizer, seed: int) -> DomainSplit:
    from datasets import load_dataset
    ds_train = load_dataset(cfg.hf_dataset, cfg.hf_config, split=cfg.train_split, revision=cfg.get("revision", "main"))
    ds_val = load_dataset(cfg.val_dataset, cfg.val_config, split=cfg.val_split)
    seq_len = int(cfg.seq_len)
    train_tpl = cfg.prompt_template
    val_tpl = cfg.val_prompt_template

    # ----- Build (prompt, answer) pairs -----
    train_pairs = []
    for r in ds_train:
        prompt = r[cfg.fields["train"]["prompt"]]
        code = r[cfg.fields["train"]["code"]]
        # Split template at the {code} placeholder so we can mask the prompt half.
        prefix = train_tpl.split("{code}")[0].format(prompt=prompt, code="")
        train_pairs.append((prefix, code))
    val_pairs = []
    for r in ds_val:
        prompt = r[cfg.fields["val"]["prompt"]]
        sol = r[cfg.fields["val"]["canonical_solution"]]
        prefix = val_tpl.split("{canonical_solution}")[0].format(prompt=prompt, canonical_solution="")
        val_pairs.append((prefix, sol))

    # ----- Decontamination: drop train rows whose code matches any HumanEval canonical_solution -----
    if cfg.preprocessing.get("decontaminate_against_val", True):
        val_code_set = {_hash(a.strip()) for _, a in val_pairs}
        before = len(train_pairs)
        train_pairs = [(p, a) for (p, a) in train_pairs if _hash(a.strip()) not in val_code_set]

    if cfg.preprocessing.get("deduplicate", True):
        keep = _dedupe([p + "|" + a for (p, a) in train_pairs])
        train_pairs = [train_pairs[i] for i in keep]

    n_unique_train = len(train_pairs)
    rng = np.random.default_rng(seed)
    train_pairs = _upsample_with_replacement(train_pairs, int(cfg.n_train_sequences), rng)
    # Val: keep all of HumanEval (no oversampling)
    val_pairs = val_pairs[: int(cfg.n_val_sequences)]

    def tokenize_pair(p, a):
        return _tokenize_completion(tokenizer, p, a, seq_len, "keep_answer")

    train = [tokenize_pair(*p) for p in train_pairs]
    val = [tokenize_pair(*p) for p in val_pairs]
    train = [e for e in train if len(e.input_ids) > 0]
    val = [e for e in val if len(e.input_ids) > 0]
    return DomainSplit(
        domain_id=cfg.id,
        train=train, val=val, seq_len=seq_len,
        n_train_unique=n_unique_train,
        notes=(
            f"MBPP train upsampled with replacement to {len(train_pairs)} (unique={n_unique_train}); "
            "HumanEval used as validation; decontaminated against HumanEval canonical_solution."
        ),
    )


def _load_smiles(cfg, tokenizer, seed: int) -> DomainSplit:
    from datasets import load_dataset
    seq_len = int(cfg.seq_len)
    try:
        ds = load_dataset(cfg.hf_dataset, cfg.get("hf_config", None), revision=cfg.get("revision", "main"))
        col = cfg.text_column
        train_rows = list(ds[cfg.train_split])
        val_rows = list(ds[cfg.val_split])
    except Exception:
        fb = cfg.fallback_dataset
        ds = load_dataset(fb.hf_dataset, fb.get("hf_config", None))
        col = fb.text_column
        train_rows = list(ds[fb.train_split])
        val_rows = list(ds[fb.val_split])

    def _to_strs(rows):
        out = []
        for r in rows:
            v = r.get(col)
            if isinstance(v, str) and v.strip():
                out.append(v.strip())
        return out

    train_texts = _to_strs(train_rows)
    val_texts = _to_strs(val_rows)

    if cfg.preprocessing.get("deduplicate", True):
        keep = _dedupe(train_texts)
        train_texts = [train_texts[i] for i in keep]
        keep = _dedupe(val_texts)
        val_texts = [val_texts[i] for i in keep]
    if cfg.preprocessing.get("drop_train_in_val", True):
        val_set = set(val_texts)
        train_texts = [t for t in train_texts if t not in val_set]

    n_unique_train = len(train_texts)
    rng = np.random.default_rng(seed)
    train_texts = _upsample_with_replacement(train_texts, int(cfg.n_train_sequences), rng)
    if len(val_texts) > int(cfg.n_val_sequences):
        idx = rng.choice(len(val_texts), size=int(cfg.n_val_sequences), replace=False)
        val_texts = [val_texts[i] for i in idx]

    train = [_tokenize_lm(tokenizer, t, seq_len) for t in train_texts]
    val = [_tokenize_lm(tokenizer, t, seq_len) for t in val_texts]
    train = [e for e in train if sum(e.attention_mask) >= 8]
    val = [e for e in val if sum(e.attention_mask) >= 8]
    return DomainSplit(
        domain_id=cfg.id,
        train=train, val=val, seq_len=seq_len,
        n_train_unique=n_unique_train,
        notes=f"SMILES upsampled with replacement to {len(train_texts)} (unique={n_unique_train}); decontaminated against val set.",
    )


_LOADERS: Dict[str, Callable] = {
    "news": _load_news,
    "pubmedqa": _load_pubmedqa,
    "code": _load_code,
    "smiles": _load_smiles,
}


def load_domain(cfg, tokenizer, seed: int = 0) -> DomainSplit:
    """Dispatch on cfg.id."""
    if cfg.id not in _LOADERS:
        raise KeyError(f"No loader registered for domain id={cfg.id!r}. "
                       f"Known: {sorted(_LOADERS)}")
    return _LOADERS[cfg.id](cfg, tokenizer, seed)
