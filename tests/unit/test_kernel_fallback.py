from types import SimpleNamespace
import pytest
import torch
import torch.nn.functional as F
from src import kernels, layers
from src.batching import BatchEngine
from src.model import decode_step
from src.quantize import dequantize_weight
from tests.base import max_error


class TestKernelFallback:
    @pytest.fixture(autouse=True)
    def broken_build(self, monkeypatch):
        self.builds = 0

        def load(*args, **kwargs):
            self.builds += 1
            raise RuntimeError("Ninja is required to load C++ extensions")
        monkeypatch.setattr(kernels.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(kernels, "load", load)
        monkeypatch.setattr(kernels, "_ext", None)
        monkeypatch.setattr(kernels, "_failed", False)

    def test_failed_build_warns_instead_of_crashing(self):
        with pytest.warns(UserWarning, match="falling back to PyTorch"):
            assert not kernels.available()

    @pytest.mark.filterwarnings("ignore:CUDA kernels failed")
    def test_failed_build_is_not_retried(self):
        for _ in range(3):
            kernels.available()
        assert self.builds == 1

    @pytest.mark.filterwarnings("ignore:CUDA kernels failed")
    def test_warns_about_a_lock_left_by_a_killed_build(self, monkeypatch, tmp_path):
        monkeypatch.setattr(kernels, "_get_build_directory", lambda name, verbose: str(tmp_path))
        (tmp_path / "lock").touch()
        with pytest.warns(UserWarning, match="delete .*lock"):
            kernels.available()


class TestAttentionKernelSwitch:
    @pytest.fixture(autouse=True)
    def working_kernels(self, monkeypatch):
        monkeypatch.setattr(layers, "use_kernels", lambda x: True)

    def test_only_used_for_its_head_size(self):
        assert layers.use_attention_kernel(None, 64)
        assert not layers.use_attention_kernel(None, 128)

    def test_can_be_switched_off(self, monkeypatch):
        monkeypatch.setattr(layers, "USE_ATTENTION_KERNEL", False)
        assert not layers.use_attention_kernel(None, 64)


class FakeKernels:
    """The CUDA extension written in PyTorch, with the same argument order as cuda/bindings.cpp."""

    def __init__(self):
        self.calls = set()

    def int8_gemv(self, w, scale, x, bias=None):
        self.calls.add("int8_gemv")
        assert scale.shape == (w.shape[0],) and x.dim() == 2 and x.is_contiguous()
        return F.linear(x, dequantize_weight(w, scale[:, None]), bias)

    def rmsnorm(self, x, weight, eps, residual=None):
        self.calls.add("rmsnorm")
        total = x if residual is None else x + residual
        out = total / (total.pow(2).mean(-1, keepdim=True) + eps).sqrt() * weight
        return [out] if residual is None else [total, out]

    def rope_(self, x, cos, sin, pos, heads, head_dim):
        self.calls.add("rope_")
        rows = x.view(len(pos), -1)[:, :heads * head_dim].view(len(pos), heads, head_dim)
        rows.copy_(layers.apply_rope(rows, cos[pos][:, None], sin[pos][:, None]))

    def silu_mul(self, gate_up):
        self.calls.add("silu_mul")
        gate, up = gate_up.chunk(2, dim=-1)
        return F.silu(gate) * up

    def attention(self, qkv, k_cache, v_cache, pos, threads, table=None):
        self.calls.add("attention")
        slots, kv, length, dim = k_cache.shape
        if table is not None:
            slots, length = len(table), table.shape[1] * length
        plain = layers.rows_and_mask(pos, torch.arange(length), slots)
        return layers.cached_attention(qkv, k_cache, v_cache, pos, qkv.shape[-1] // dim - 2 * kv, plain, table)


class TestKernelWiring:
    @pytest.fixture
    def ext(self, monkeypatch, tiny_cfg):
        ext = FakeKernels()
        monkeypatch.setattr(kernels, "_ext", ext)
        monkeypatch.setattr(kernels, "HEAD_DIM", tiny_cfg.head_dim)
        return ext

    def step(self, model):
        shape = (model.cfg.num_hidden_layers, 3, model.cfg.num_key_value_heads, 12, model.cfg.head_dim)
        noise = torch.Generator().manual_seed(0)
        k_cache, v_cache = (torch.randn(shape, generator=noise) for _ in range(2))
        cos, sin = layers.rope_tables(12, model.cfg.head_dim, model.cfg.rope_theta)
        logits = decode_step(torch.tensor([[7], [8], [9]]), torch.tensor([5, 2, 0]), model.weights, model.cfg,
                             k_cache, v_cache, cos, sin, torch.arange(12))
        return logits, k_cache, v_cache

    def test_a_step_through_the_kernels_matches_pytorch(self, tiny_int8, ext, monkeypatch):
        plain = self.step(tiny_int8)
        assert not ext.calls
        monkeypatch.setattr(layers, "use_kernels", lambda x: True)
        fused = self.step(tiny_int8)
        assert ext.calls == {"int8_gemv", "rmsnorm", "rope_", "silu_mul", "attention"}
        assert all(max_error(a, b) < 1e-4 for a, b in zip(fused, plain))

    def test_the_batch_engine_through_the_kernels(self, tiny_int8, ext, monkeypatch):
        monkeypatch.setattr(layers, "use_kernels", lambda x: True)
        model = tiny_int8.with_eos()
        prompts = [torch.randint(0, 256, (1, n)) for n in (5, 70, 130)]
        engine = BatchEngine(model.weights, model.cfg, slots=3, max_len=256)
        replies = [engine.submit(p, 70, 0.0, 1.0) for p in prompts]
        assert [list(r) for r in replies] == [model.reply(p, 70) for p in prompts]
        assert "attention" in ext.calls

    @pytest.mark.parametrize("on_gpu, switch, built, used", [
        (True, True, True, True), (False, True, True, False), (True, False, True, False), (True, True, False, False),
    ], ids=["used", "cpu tensor", "switched off", "not built"])
    def test_when_kernels_are_used(self, monkeypatch, on_gpu, switch, built, used):
        monkeypatch.setattr(layers, "USE_FUSED", switch)
        monkeypatch.setattr(kernels, "available", lambda: built)
        assert layers.use_kernels(SimpleNamespace(is_cuda=on_gpu)) is used
