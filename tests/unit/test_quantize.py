import pytest
import torch
from src.quantize import quantize_weight, dequantize_weight, quantize_model, memory


class TestQuantizeWeight:
    def round_trip(self, w):
        return dequantize_weight(*quantize_weight(w))

    def test_known_row(self):
        q, scales = quantize_weight(torch.tensor([[254.0, -254.0, 2.0, 0.0]]))
        assert scales.tolist() == [[2.0]]
        assert q.tolist() == [[127, -127, 1, 0]]
        assert q.dtype == torch.int8

    def test_error_is_at_most_half_a_step(self):
        torch.manual_seed(0)
        w = torch.randn(64, 256)
        _, scales = quantize_weight(w)
        assert ((self.round_trip(w) - w).abs() <= scales / 2 + 1e-6).all()

    def test_each_row_gets_its_own_scale(self):
        w = torch.tensor([[1000.0, -500.0], [0.001, -0.0005]])
        assert torch.allclose(self.round_trip(w), w, rtol=0.01)

    def test_zero_row(self):
        w = torch.zeros(2, 8)
        _, scales = quantize_weight(w)
        assert (scales > 0).all()
        assert torch.equal(self.round_trip(w), w)


class TestQuantizeModel:
    @pytest.mark.parametrize("key, is_quantized", [
        ("model.layers.0.self_attn.qkv_proj.weight", True),
        ("model.layers.0.mlp.down_proj.weight", True),
        ("model.embed_tokens.weight", True),
        ("lm_head.weight", True),
        ("model.layers.0.self_attn.qkv_proj.bias", False),
        ("model.norm.weight", False),
    ])
    def test_only_matrices_are_quantized(self, tiny_fp32, key, is_quantized):
        weights = {**tiny_fp32.weights, "lm_head.weight": tiny_fp32.weights["model.embed_tokens.weight"]}
        assert isinstance(quantize_model(weights)[key], tuple) == is_quantized

    def test_memory_counts_weights_and_scales(self):
        weights = {"a": (torch.zeros(4, 10, dtype=torch.int8), torch.zeros(4, 1)), "b": torch.zeros(5)}
        assert memory(weights) == (76, 56, 20)
