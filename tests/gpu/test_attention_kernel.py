import pytest
import torch
from src import kernels, layers
from src.generate import greedy_graph
from tests.base import Prompts, relative_error


class TestAttentionKernel:
    H, KV, D = 14, 2, 64

    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch):
        assert kernels.available(), "the CUDA kernels failed to build"
        torch.manual_seed(0)
        self.monkeypatch = monkeypatch

    def inputs(self, starts, tokens, length):
        S = len(starts) * tokens
        qkv = torch.randn(S, 1, (self.H + 2 * self.KV) * self.D, device="cuda")
        # the unused part of the cache is junk, which must not leak in
        k, v = (torch.full((len(starts), self.KV, length, self.D), 50.0, device="cuda") for _ in range(2))
        for slot, n in enumerate(starts):
            k[slot, :, :n].normal_()
            v[slot, :, :n].normal_()
        pos = torch.tensor([n + i for n in starts for i in range(tokens)], device="cuda")
        return qkv, k, v, pos

    def check(self, starts, tokens, length):
        qkv, k, v, pos = self.inputs(starts, tokens, length)
        k_plain, v_plain = k.clone(), v.clone()
        plain = layers.rows_and_mask(pos, torch.arange(length, device="cuda"), len(starts))
        expected = layers.cached_attention(qkv, k_plain, v_plain, pos, self.H, plain)
        assert relative_error(layers.cached_attention(qkv, k, v, pos, self.H), expected) < 1e-5
        assert torch.equal(k, k_plain)
        assert torch.equal(v, v_plain)

    @pytest.mark.parametrize("threads", [64, 256, 512, 1024])
    @pytest.mark.parametrize("filled", [0, 1, 3, 4, 127, 128, 500, 2047])
    def test_one_token(self, filled, threads):
        self.monkeypatch.setattr(kernels, "ATTENTION_THREADS", threads)
        self.check([filled], 1, 2048)

    @pytest.mark.parametrize("tokens", [4, 8])
    @pytest.mark.parametrize("filled", [0, 5, 300])
    def test_several_tokens_in_one_slot(self, filled, tokens):
        self.check([filled], tokens, 512)

    def test_requests_of_different_lengths(self):
        self.check([0, 5, 511, 64, 17, 1, 300, 33], 1, 512)

    def test_several_tokens_in_several_slots(self):
        self.check([0, 5, 300], 4, 512)

    @pytest.mark.parametrize("starts, tokens", [([0, 63, 64, 65, 500, 17, 128, 319], 1), ([60, 0, 200], 8)])
    def test_pages_match_a_cache_in_one_piece(self, starts, tokens):
        length, page, slots = 512, 64, len(starts)
        qkv, k, v, pos = self.inputs(starts, tokens, length)
        order = torch.randperm(slots * length // page, device="cuda")
        table = order.view(slots, -1)
        pools = []
        for cache in (k, v):
            pool = torch.empty(len(order), self.KV, page, self.D, device="cuda")
            pool[table] = cache.view(slots, self.KV, -1, page, self.D).transpose(1, 2)
            pools.append(pool)
        whole = kernels.attention(qkv, k, v, pos)
        assert torch.equal(kernels.attention(qkv, *pools, pos, table), whole)
        for cache, pool in zip((k, v), pools):
            assert torch.equal(pool[table].transpose(1, 2).flatten(2, 3), cache)

    def test_rejects_pages_of_a_bad_size(self):
        qkv, k, v, pos = self.inputs([3], 1, 48)
        with pytest.raises(RuntimeError):
            kernels.attention(qkv, k, v, pos, torch.zeros(1, 1, dtype=torch.long, device="cuda"))

    def test_same_tokens_with_and_without_it(self, model, chat_ids):
        ids = chat_ids(Prompts.UNIT_TESTS)
        outputs = []
        for on in (True, False):
            self.monkeypatch.setattr(layers, "USE_ATTENTION_KERNEL", on)
            outputs.append(greedy_graph(ids, model.weights, model.cfg, 300))
        assert torch.equal(*outputs)

    @pytest.mark.parametrize("threads", [32, 100, 2048])
    def test_rejects_bad_thread_counts(self, threads):
        self.monkeypatch.setattr(kernels, "ATTENTION_THREADS", threads)
        with pytest.raises(RuntimeError):
            kernels.attention(*self.inputs([3], 1, 16))

    def test_rejects_bad_shapes(self):
        qkv, k, v, pos = self.inputs([3], 1, 16)
        for args in ((qkv[..., :-64], k, v, pos), (qkv, k[..., :32].contiguous(), v, pos), (qkv, k, v[:, :, :8].contiguous(), pos),
                     (qkv, k, v, pos.repeat(2)), (qkv, k, v, pos.int())):
            with pytest.raises(RuntimeError):
                kernels.attention(*args)
