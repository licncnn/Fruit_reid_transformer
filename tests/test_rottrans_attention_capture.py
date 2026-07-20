import importlib.util
from pathlib import Path

import torch


def _load_vit_module():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "third_party"
        / "RotTrans"
        / "model"
        / "backbones"
        / "vit_pytorch.py"
    )
    spec = importlib.util.spec_from_file_location("rottrans_vit_pytorch", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_attention_forward_captures_last_attention_probabilities():
    vit_pytorch = _load_vit_module()
    attention = vit_pytorch.Attention(dim=16, num_heads=4, qkv_bias=True)
    tokens = torch.randn(2, 5, 16)

    output = attention(tokens)

    assert output.shape == tokens.shape
    assert attention.last_attn.shape == (2, 4, 5, 5)
    assert torch.allclose(attention.last_attn.sum(dim=-1), torch.ones(2, 4, 5), atol=1e-5)
