import numpy as np

from src.utils.activation_cache import ActivationCacheWriter, ActivationCache


def test_roundtrip(tmp_path):
    n_seq, n_layers, d_model = 50, 4, 8
    writer = ActivationCacheWriter(
        root=tmp_path / "cache", domain_id="dom",
        n_sequences=n_seq, n_layers=n_layers, d_model=d_model, dtype="float16",
    )
    rng = np.random.default_rng(0)
    for i in range(5):
        b = rng.standard_normal(size=(10, n_layers, d_model)).astype(np.float32)
        writer.write_batch(b)
    writer.close()

    cache = ActivationCache(tmp_path / "cache")
    assert cache.domain_id == "dom"
    assert cache.n_layers == n_layers
    assert cache.d_model == d_model
    assert cache.n_sequences == n_seq
    arr = cache.layer(0)
    assert arr.shape == (n_seq, d_model)


def test_overflow_raises(tmp_path):
    writer = ActivationCacheWriter(
        root=tmp_path / "c2", domain_id="x",
        n_sequences=4, n_layers=1, d_model=2, dtype="float16",
    )
    import pytest
    with pytest.raises(RuntimeError):
        writer.write_batch(np.zeros((5, 1, 2), dtype=np.float32))
