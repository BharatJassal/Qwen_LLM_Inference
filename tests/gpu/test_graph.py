import pytest
import torch
from src.generate import sample
from tests.base import Prompts


class TestCudaGraph:
    @pytest.fixture
    def ids(self, chat_ids):
        return chat_ids(Prompts.UNIT_TESTS)

    @torch.no_grad()
    def sample_without_graph(self, model, ids, n, temperature, top_p):
        out = []
        logits, cache = model.step(ids)
        for _ in range(n):
            token = sample(logits[0, -1, :], temperature, top_p)
            if token.item() in model.cfg.eos_token_ids:
                break
            out.append(token.item())
            logits, cache = model.step(token.view(1, 1), cache)
        return out

    def test_greedy_matches_cached(self, model, ids):
        assert torch.equal(model.graph(ids, 300), model.cached(ids, 300))

    def test_sampling_matches_with_the_same_seed(self, model, ids):
        torch.manual_seed(0)
        plain = self.sample_without_graph(model, ids, 100, 0.8, 0.9)
        torch.manual_seed(0)
        assert model.stream(ids, 100, 0.8, 0.9) == plain

    def test_zero_new_tokens(self, fp32, ids):
        assert torch.equal(fp32.graph(ids, 0), ids)
