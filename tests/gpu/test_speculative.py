import pytest
import torch
from benchmark.bench_speculative import PROMPTS
from src.speculative import greedy_speculative
from tests.base import Prompts

COPY = PROMPTS["Edit code"]


class TestSpeculative:
    @pytest.mark.parametrize("text", [COPY, Prompts.UNIT_TESTS])
    def test_same_tokens_as_the_plain_graph(self, model, chat_ids, text):
        ids = chat_ids(text)
        assert torch.equal(greedy_speculative(ids, model.weights, model.cfg, 300), model.graph(ids, 300))

    def test_sampling_matches_with_the_same_seed(self, model, chat_ids):
        ids = chat_ids(COPY)
        torch.manual_seed(0)
        plain = model.stream(ids, 100, 0.8, 0.9)
        torch.manual_seed(0)
        assert list(model.speculative(0.8, 0.9).stream(ids, 100)) == plain

    def test_copying_takes_fewer_steps(self, model, chat_ids):
        decoder = model.speculative()
        tokens = list(decoder.stream(chat_ids(COPY), 100))
        assert decoder.steps < len(tokens) / 2
