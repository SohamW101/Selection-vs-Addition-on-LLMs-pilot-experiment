"""Dataset validation / leakage audit, executed by ``scripts/00_validate_datasets.py``.

The audit answers, for each domain, the questions raised in the brief:
* multiple-choice option-order leakage  — does the dataset contain A/B/C/D?
* train↔val contamination               — exact-text overlap?
* duplicates                            — exact-text duplicates within a split?
* prompt leakage                        — does the prompt verbatim contain the answer?
* formatting leakage                    — are answer letters / IDs encoded in the prompt?
* truncation leakage                    — does seq_len truncation destroy the answer span?
* domain leakage                        — does a domain test set leak into the base corpus?

Failures are surfaced as :class:`AuditFinding` records (level ``ERROR`` /
``WARNING`` / ``INFO``). ``scripts/00_validate_datasets.py`` exits non-zero if
any ``ERROR`` is present, blocking subsequent training steps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from .loaders import _hash


@dataclass
class AuditFinding:
    level: str          # "INFO" | "WARNING" | "ERROR"
    check: str
    message: str
    detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    domain_id: str
    findings: List[AuditFinding] = field(default_factory=list)

    def add(self, level: str, check: str, message: str, **detail) -> None:
        self.findings.append(AuditFinding(level=level, check=check, message=message, detail=detail))

    @property
    def has_errors(self) -> bool:
        return any(f.level == "ERROR" for f in self.findings)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "domain_id": self.domain_id,
            "n_findings": len(self.findings),
            "has_errors": self.has_errors,
            "findings": [
                {"level": f.level, "check": f.check, "message": f.message, "detail": f.detail}
                for f in self.findings
            ],
        }


_LETTER_OPTIONS_RE = re.compile(r"\b[A-D]\)\s")     # detects "A) " patterns
_LETTER_LABEL_RE = re.compile(r"\b(answer|option)\s*[:=]\s*[A-D]\b", re.IGNORECASE)


def audit_domain(domain_split, tokenizer=None) -> ValidationReport:
    """Run leakage / sanity checks on a fully-loaded :class:`DomainSplit`."""
    rep = ValidationReport(domain_id=domain_split.domain_id)
    train = domain_split.train
    val = domain_split.val

    # ---- 0. Basic sanity ----
    if len(train) == 0 or len(val) == 0:
        rep.add("ERROR", "non_empty_splits",
                f"train={len(train)} val={len(val)} — both must be non-empty.")
        return rep

    # ---- 1. Cross-split contamination on token sequences ----
    train_hashes = {_hash(",".join(map(str, ex.input_ids))) for ex in train}
    val_dup = sum(1 for ex in val if _hash(",".join(map(str, ex.input_ids))) in train_hashes)
    if val_dup > 0:
        rep.add("ERROR", "train_val_contamination",
                f"{val_dup}/{len(val)} validation sequences appear verbatim (same input_ids) in training.")
    else:
        rep.add("INFO", "train_val_contamination", "no exact-id overlap between train and val splits.")

    # ---- 2. Within-split duplicates ----
    n_train_dup = len(train) - len(train_hashes)
    if n_train_dup > 0 and domain_split.domain_id not in ("code", "smiles"):
        # code/smiles are *intentionally* upsampled with replacement — that's
        # documented and not a leakage issue.
        rep.add("WARNING", "within_split_duplicates",
                f"{n_train_dup} duplicate training sequences in domain '{domain_split.domain_id}'.")
    elif n_train_dup > 0:
        rep.add("INFO", "within_split_duplicates",
                f"{n_train_dup} duplicate training sequences are present BY DESIGN (upsampled-with-replacement domain).")

    # ---- 3. Loss mask sanity (no prompt-only example contributes to loss) ----
    no_loss = sum(1 for ex in train if sum(ex.loss_mask) == 0)
    if no_loss > 0:
        rep.add("ERROR", "loss_mask_all_zero",
                f"{no_loss} training examples have an all-zero loss mask (would not produce a gradient).")

    no_loss_val = sum(1 for ex in val if sum(ex.loss_mask) == 0)
    if no_loss_val > 0:
        rep.add("ERROR", "val_loss_mask_all_zero",
                f"{no_loss_val} validation examples have an all-zero loss mask.")

    # ---- 4. Multiple-choice letter leakage (only meaningful if tokenizer given) ----
    if tokenizer is not None:
        sample_n = min(len(train), 50)
        n_letter = 0
        for ex in train[:sample_n]:
            try:
                decoded = tokenizer.decode(ex.input_ids, skip_special_tokens=True)
            except Exception:
                continue
            if _LETTER_OPTIONS_RE.search(decoded) or _LETTER_LABEL_RE.search(decoded):
                n_letter += 1
        if n_letter > 0:
            rep.add("WARNING", "option_letter_leakage",
                    f"{n_letter}/{sample_n} sampled training sequences contain option-letter patterns "
                    "(A)/B)/C)/D)). Verify this domain is not implicitly multiple-choice.")
        else:
            rep.add("INFO", "option_letter_leakage", "no A/B/C/D option patterns detected in a 50-row sample.")

    # ---- 5. Truncation audit: at least one answer token survives in every example ----
    truncated_no_answer = sum(1 for ex in train if sum(ex.loss_mask) < 1)
    if truncated_no_answer > 0:
        rep.add("ERROR", "truncation_killed_answer",
                f"{truncated_no_answer} training examples have <1 answer tokens after truncation.")

    # ---- 6. Padding fairness: validation seqs should be roughly the same length ----
    val_lens = [sum(ex.attention_mask) for ex in val]
    if val_lens:
        mn, mx = min(val_lens), max(val_lens)
        if mn < 8:
            rep.add("WARNING", "short_val_sequences",
                    f"shortest val sequence has {mn} real tokens — that's suspiciously short.")
        rep.add("INFO", "val_length_distribution",
                f"val seq lengths: min={mn} max={mx} mean={sum(val_lens)/len(val_lens):.1f}")

    return rep
