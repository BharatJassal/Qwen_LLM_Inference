import pytest
import torch
from safetensors.torch import save_file
from src.loader import load_weights

LAYER = "model.layers.0."


class TestLoadWeights:
    @pytest.fixture
    def raw(self):
        weights = {"model.norm.weight": torch.randn(4)}
        for name, rows in (("q", 8), ("k", 2), ("v", 2)):
            weights[f"{LAYER}self_attn.{name}_proj.weight"] = torch.randn(rows, 4)
            weights[f"{LAYER}self_attn.{name}_proj.bias"] = torch.randn(rows)
        for name in ("gate", "up"):
            weights[f"{LAYER}mlp.{name}_proj.weight"] = torch.randn(6, 4)
        return {key: w.half() for key, w in weights.items()}

    @pytest.fixture
    def loaded(self, raw, tmp_path):
        path = str(tmp_path / "model.safetensors")
        save_file(raw, path)
        return load_weights(path)

    @pytest.mark.parametrize("merged, parts", [
        ("self_attn.qkv_proj.weight", ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"]),
        ("self_attn.qkv_proj.bias", ["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"]),
        ("mlp.gate_up_proj.weight", ["mlp.gate_proj.weight", "mlp.up_proj.weight"]),
    ])
    def test_projections_are_merged_in_order(self, raw, loaded, merged, parts):
        assert torch.equal(loaded[LAYER + merged], torch.cat([raw[LAYER + p] for p in parts]).float())
        assert not any(LAYER + p in loaded for p in parts)

    def test_everything_is_fp32(self, loaded):
        assert all(w.dtype == torch.float32 for w in loaded.values())
