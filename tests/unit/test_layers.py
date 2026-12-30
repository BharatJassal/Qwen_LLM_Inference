import torch
import torch.nn.functional as F
from src.layers import rmsnorm, add_rmsnorm, rope_tables, apply_rope, rope_, silu_mul, linear, embedding
from src.quantize import quantize_weight, dequantize_weight


class TestRMSNorm:
    def test_by_hand(self):
        out = rmsnorm(torch.tensor([3.0, 4.0]), torch.tensor([1.0, 2.0]), eps=0.0)
        assert torch.allclose(out, torch.tensor([3.0, 8.0]) / 12.5 ** 0.5)

    def test_zeros_stay_finite(self):
        assert torch.equal(rmsnorm(torch.zeros(8), torch.ones(8), eps=1e-6), torch.zeros(8))

    def test_add_rmsnorm_is_add_then_norm(self):
        x, r, w = torch.randn(2, 3, 16), torch.randn(2, 3, 16), torch.randn(16)
        total, normed = add_rmsnorm(x, r, w, 1e-6)
        assert torch.equal(total, x + r)
        assert torch.equal(normed, rmsnorm(x + r, w, 1e-6))


class TestRoPE:
    cos, sin = rope_tables(50, 8, 10000.0)

    def rotate(self, x, pos):
        return apply_rope(x, self.cos[pos], self.sin[pos])

    def test_position_zero_is_unchanged(self):
        x = torch.randn(8)
        assert torch.equal(self.rotate(x, 0), x)

    def test_length_is_preserved(self):
        x = torch.randn(50, 8)
        assert torch.allclose(self.rotate(x, torch.arange(50)).norm(dim=-1), x.norm(dim=-1))

    def test_score_depends_only_on_distance(self):
        torch.manual_seed(0)
        q, k = torch.randn(8), torch.randn(8)
        near = self.rotate(q, 3) @ self.rotate(k, 1)
        far = self.rotate(q, 43) @ self.rotate(k, 41)
        other = self.rotate(q, 3) @ self.rotate(k, 2)
        assert torch.allclose(near, far, atol=1e-4)
        assert not torch.allclose(near, other, atol=1e-4)

    def test_in_place_rotates_q_and_k_but_not_v(self):
        qkv = torch.randn(2, 1, 40)
        before = qkv.clone()
        pos = torch.tensor([3, 11])
        rope_(qkv, self.cos, self.sin, pos, heads=4, head_dim=8)
        expected = self.rotate(before[..., :32].view(2, 4, 8), pos[:, None])
        assert torch.equal(qkv[..., :32].view(2, 4, 8), expected)
        assert torch.equal(qkv[..., 32:], before[..., 32:])


class TestProjections:
    def test_silu_mul_splits_gate_and_up(self):
        gate, up = torch.randn(3, 16), torch.randn(3, 16)
        assert torch.equal(silu_mul(torch.cat([gate, up], dim=-1)), F.silu(gate) * up)

    def test_int8_matches_dequantized_weights(self):
        q = quantize_weight(torch.randn(16, 8))
        w = dequantize_weight(*q)
        x, ids = torch.randn(2, 3, 8), torch.tensor([[0, 5, 15]])
        assert torch.allclose(linear(x, {"w": q}, "w"), x @ w.T, atol=1e-6)
        assert torch.equal(embedding(ids, q), w[ids])
