from src.utils.config import load_pilot_config


def test_pilot_config_inlines_subconfigs():
    cfg = load_pilot_config("configs/pilot.yaml")
    # model sub-tree is inlined
    assert cfg.model.hf_id == "EleutherAI/pythia-1.4b"
    assert cfg.model.n_layers == 24
    # all 4 domains are inlined
    domain_ids = [d.id for d in cfg.domains]
    assert set(domain_ids) == {"news", "pubmedqa", "code", "smiles"}
    # finetuning methods inlined
    method_names = {m.name for m in cfg.finetuning.methods}
    assert {"ia3", "lora_r4", "lora_r16", "lora_r64"}.issubset(method_names)
    # compatibility metric inlined
    assert cfg.compatibility.metric.name == "pca_residual"
