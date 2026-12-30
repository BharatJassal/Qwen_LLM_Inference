import pytest
import torch
from src import kernels, layers
from src.quantize import get_weight
from tests.base import Prompts, relative_error

BATCHES = range(1, kernels.MAX_BATCH + 1)
PROJECTIONS = ["self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj"]


class TestInt8Kernel:
    @pytest.fixture(autouse=True)
    def setup(self, int8):
        assert kernels.available(), "the CUDA kernels failed to build"
        torch.manual_seed(0)
        self.weights = int8.weights

    def run(self, name, x, bias=None):
        return kernels.int8_gemv(*self.weights[f"model.layers.0.{name}.weight"], x, bias)

    def reference(self, name, x):
        return x @ get_weight(self.weights, f"model.layers.0.{name}.weight").T

    def inputs(self, name, batch):
        w, _ = self.weights[f"model.layers.0.{name}.weight"]
        return torch.randn(batch, w.shape[1], device="cuda")

    @pytest.mark.parametrize("batch", BATCHES)
    @pytest.mark.parametrize("name", PROJECTIONS)
    def test_matches_pytorch(self, name, batch):
        x = self.inputs(name, batch)
        assert relative_error(self.run(name, x), self.reference(name, x)) < 1e-5

    @pytest.mark.parametrize("batch", BATCHES)
    @pytest.mark.parametrize("name", PROJECTIONS)
    def test_batching_is_bit_identical(self, name, batch):
        x = self.inputs(name, batch)
        alone = torch.stack([self.run(name, row.contiguous()) for row in x])
        assert torch.equal(self.run(name, x), alone)

    def test_bias(self):
        name = "self_attn.qkv_proj"
        x, bias = self.inputs(name, 4), self.weights[f"model.layers.0.{name}.bias"]
        assert relative_error(self.run(name, x, bias), self.reference(name, x) + bias) < 1e-5

    @pytest.mark.parametrize("shape, bias_len", [
        ((kernels.MAX_BATCH + 1, 896), 1152),
        ((3, 900), 1152),
        ((4, 896), 1151),
    ], ids=["batch", "width", "bias"])
    def test_bad_shapes_are_rejected(self, shape, bias_len):
        with pytest.raises(RuntimeError):
            self.run("self_attn.qkv_proj", torch.randn(shape, device="cuda"), torch.zeros(bias_len, device="cuda"))

    @pytest.mark.parametrize("batch", [9, 16, 17, 32, 33, 64, 256])
    @pytest.mark.parametrize("name", PROJECTIONS)
    def test_gemm_matches_pytorch(self, name, batch):
        x = self.inputs(name, batch)
        out = kernels.int8_gemm(*self.weights[f"model.layers.0.{name}.weight"], x)
        assert relative_error(out, self.reference(name, x)) < 1e-5

    def test_gemm_bias(self):
        name = "self_attn.qkv_proj"
        x, bias = self.inputs(name, 40), self.weights[f"model.layers.0.{name}.bias"]
        out = kernels.int8_gemm(*self.weights[f"model.layers.0.{name}.weight"], x, bias)
        assert relative_error(out, self.reference(name, x) + bias) < 1e-5

    @pytest.mark.parametrize("shape, bias_len", [((0, 896), 1152), ((20, 900), 1152), ((20, 896), 1151)],
                             ids=["empty", "width", "bias"])
    def test_gemm_rejects_bad_shapes(self, shape, bias_len):
        with pytest.raises(RuntimeError):
            kernels.int8_gemm(*self.weights["model.layers.0.self_attn.qkv_proj.weight"],
                              torch.randn(shape, device="cuda"), torch.zeros(bias_len, device="cuda"))

    @pytest.mark.parametrize("length", [9, 40, 64])
    def test_prompt_matches_expanded_weights(self, int8, chat_ids, monkeypatch, length):
        ids = chat_ids(Prompts.UNIT_TESTS).repeat(1, 4)[:, :length]
        with_kernel = int8.logits(ids)
        monkeypatch.setattr(kernels, "MAX_GEMM_BATCH", kernels.MAX_BATCH)
        assert relative_error(with_kernel, int8.logits(ids)) < 1e-4

    def test_decode_matches_plain_pytorch(self, int8, chat_ids, monkeypatch):
        ids = chat_ids(Prompts.SUNSET)
        with_kernels = int8.reply(ids, 200)
        monkeypatch.setattr(layers, "USE_FUSED", False)
        assert int8.reply(ids, 200) == with_kernels
