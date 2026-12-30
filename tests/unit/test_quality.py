import math
import pytest
import torch
from benchmark.bench_quality import Engine, LlamaCpp


class TestEnginePerplexity:
    WINDOW = 16

    @pytest.fixture
    def ids(self):
        return torch.randint(0, 256, (40,), generator=torch.Generator().manual_seed(0))

    def by_hand(self, model, ids, windows):
        losses = []
        for w in range(windows):
            part = ids[w * self.WINDOW:(w + 1) * self.WINDOW]
            probs = model.logits(part[None])[0].softmax(dim=-1)
            losses += [-math.log(probs[i, part[i + 1]]) for i in range(self.WINDOW // 2, self.WINDOW - 1)]
        return math.exp(sum(losses) / len(losses))

    def test_scores_the_second_half_of_each_window(self, tiny, ids):
        got = Engine(tiny.weights, tiny.cfg, self.WINDOW).perplexity(ids, 2)
        assert got == pytest.approx(self.by_hand(tiny, ids, 2), rel=1e-4)


class TestLlamaOutput:
    def test_reads_the_final_estimate(self):
        assert LlamaCpp.parse("[1]4.1,[2]5.2\nFinal estimate: PPL = 5.9070 +/- 0.01432\n") == 5.907

    def test_a_failed_run_is_an_error(self):
        with pytest.raises(RuntimeError, match="failed to load model"):
            LlamaCpp.parse("error: failed to load model")
