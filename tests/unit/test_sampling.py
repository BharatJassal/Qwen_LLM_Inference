import pytest
import torch
from src.generate import sample


class TestSample:
    PROBS = torch.tensor([0.15, 0.5, 0.05, 0.3])

    def draws(self, temperature, top_p, n=2000):
        torch.manual_seed(0)
        return torch.cat([sample(self.PROBS.log(), temperature, top_p) for _ in range(n)])

    def test_temperature_zero_is_greedy(self):
        assert sample(self.PROBS.log(), 0.0, 0.9).item() == 1

    @pytest.mark.parametrize("top_p, allowed", [
        (0.01, {1}),
        (0.4, {1}),
        (0.7, {1, 3}),
        (0.9, {0, 1, 3}),
        (1.0, {0, 1, 2, 3}),
    ])
    def test_top_p_keeps_the_smallest_set_that_reaches_p(self, top_p, allowed):
        assert set(self.draws(1.0, top_p).tolist()) == allowed

    def test_top_p_stops_exactly_at_p(self):
        self.PROBS = torch.tensor([0.5, 0.25, 0.25])
        assert set(self.draws(1.0, 0.5).tolist()) == {0}

    def test_almost_zero_temperature_is_greedy(self):
        assert sample(self.PROBS.log() * 20, 1e-40, 0.9).item() == 1

    def test_input_is_not_changed(self):
        logits = self.PROBS.log()
        sample(logits, 0.8, 0.5)
        assert torch.equal(logits, self.PROBS.log())

    def test_draws_follow_the_probabilities(self):
        freq = torch.bincount(self.draws(1.0, 1.0, n=5000), minlength=4) / 5000
        assert torch.allclose(freq, self.PROBS, atol=0.03)

    def test_low_temperature_favours_the_best_token(self):
        cold, hot = self.draws(0.5, 1.0), self.draws(2.0, 1.0)
        assert (cold == 1).sum() > (hot == 1).sum()

    def test_same_seed_gives_the_same_tokens(self):
        assert torch.equal(self.draws(0.8, 0.9, n=50), self.draws(0.8, 0.9, n=50))
