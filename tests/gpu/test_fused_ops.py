import pytest
import torch
from src import kernels, layers
from tests.base import relative_error


class TestFusedOps:
    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch):
        assert kernels.available(), "the CUDA kernels failed to build"
        torch.manual_seed(0)
        self.monkeypatch = monkeypatch
        self.cos, self.sin = (t.cuda() for t in layers.rope_tables(64, 64, 1000000.0))

    def rand(self, *shape):
        return torch.randn(shape, device="cuda")

    def fused_and_plain(self, fn, *args):
        results = []
        for fused in (True, False):
            self.monkeypatch.setattr(layers, "USE_FUSED", fused)
            results.append(fn(*[a.clone() for a in args]))
        return results

    @pytest.mark.parametrize("shape", [(1, 1, 896), (8, 1, 896), (2, 37, 896), (2, 1, 1536)])
    def test_rmsnorm(self, shape):
        w = self.rand(shape[-1])
        fused, plain = self.fused_and_plain(lambda x: layers.rmsnorm(x, w, 1e-6), self.rand(*shape))
        assert relative_error(fused, plain) < 1e-6

    @pytest.mark.parametrize("shape", [(1, 1, 896), (8, 1, 896), (2, 37, 896)])
    def test_add_rmsnorm(self, shape):
        w = self.rand(896)
        fused, plain = self.fused_and_plain(lambda x, r: layers.add_rmsnorm(x, r, w, 1e-6),
                                            self.rand(*shape), self.rand(*shape))
        assert torch.equal(fused[0], plain[0])
        assert relative_error(fused[1], plain[1]) < 1e-6

    @pytest.mark.parametrize("tokens", [1, 8, 37])
    def test_rope(self, tokens):
        qkv = self.rand(tokens, 1, 1152)
        pos = torch.randint(0, 64, (tokens,), device="cuda")

        def rotate(x):
            layers.rope_(x, self.cos, self.sin, pos, 16, 64)
            return x
        fused, plain = self.fused_and_plain(rotate, qkv)
        assert torch.equal(fused, plain)
        assert torch.equal(fused[..., 1024:], qkv[..., 1024:])

    def test_rope_with_128_wide_heads(self):
        self.cos, self.sin = (t.cuda() for t in layers.rope_tables(64, 128, 1000000.0))
        pos = torch.randint(0, 64, (8,), device="cuda")

        def rotate(x):
            layers.rope_(x, self.cos, self.sin, pos, 14, 128)
            return x
        fused, plain = self.fused_and_plain(rotate, self.rand(8, 1, 2048))
        assert torch.equal(fused, plain)

    @pytest.mark.parametrize("shape", [(1, 1, 9728), (5, 3, 9728), (2, 1, 17920)])
    def test_silu_mul(self, shape):
        assert relative_error(*self.fused_and_plain(layers.silu_mul, self.rand(*shape))) < 1e-6

    def test_rmsnorm_rejects_bad_shapes(self):
        with pytest.raises(RuntimeError):
            kernels.rmsnorm(self.rand(2, 896), self.rand(895), 1e-6)
        with pytest.raises(RuntimeError):
            kernels.add_rmsnorm(self.rand(2, 896), self.rand(3, 896), self.rand(896), 1e-6)

    @pytest.mark.parametrize("width, positions", [(1152, 2), (1000, 3)])
    def test_rope_rejects_bad_shapes(self, width, positions):
        pos = torch.zeros(positions, dtype=torch.long, device="cuda")
        with pytest.raises(RuntimeError):
            kernels.rope_(self.rand(3, width), self.cos, self.sin, pos, 16, 64)

    def test_silu_mul_rejects_odd_width(self):
        with pytest.raises(RuntimeError):
            kernels.silu_mul(self.rand(2, 9727))
