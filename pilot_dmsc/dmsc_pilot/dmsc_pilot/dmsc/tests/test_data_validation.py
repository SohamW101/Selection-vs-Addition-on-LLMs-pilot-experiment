"""Tests for the leakage / validation auditor that DO NOT require HF datasets
to be downloaded — we synthesise tiny DomainSplit objects directly."""
from src.data.loaders import DomainSplit, TokenizedExample
from src.data.validation import audit_domain


def _ex(input_ids, loss_mask=None, attn=None):
    if loss_mask is None:
        loss_mask = [1] * len(input_ids)
    if attn is None:
        attn = [1] * len(input_ids)
    return TokenizedExample(input_ids=input_ids, loss_mask=loss_mask, attention_mask=attn)


def test_clean_split_passes():
    split = DomainSplit(
        domain_id="clean",
        train=[_ex([1, 2, 3]), _ex([4, 5, 6]), _ex([7, 8, 9])],
        val=[_ex([10, 11, 12]), _ex([13, 14, 15])],
        seq_len=3, n_train_unique=3,
    )
    rep = audit_domain(split)
    assert not rep.has_errors


def test_detects_train_val_contamination():
    split = DomainSplit(
        domain_id="leaky",
        train=[_ex([1, 2, 3]), _ex([4, 5, 6])],
        val=[_ex([1, 2, 3]), _ex([7, 8, 9])],          # first val == first train
        seq_len=3, n_train_unique=2,
    )
    rep = audit_domain(split)
    assert rep.has_errors
    assert any(f.check == "train_val_contamination" for f in rep.findings)


def test_detects_all_zero_loss_mask():
    split = DomainSplit(
        domain_id="bad",
        train=[_ex([1, 2, 3], loss_mask=[0, 0, 0])],
        val=[_ex([4, 5, 6])],
        seq_len=3, n_train_unique=1,
    )
    rep = audit_domain(split)
    assert rep.has_errors
    assert any(f.check == "loss_mask_all_zero" for f in rep.findings)
