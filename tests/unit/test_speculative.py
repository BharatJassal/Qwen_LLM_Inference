import pytest
import torch
from src.speculative import PromptLookup, greedy_speculative


class TestPromptLookup:
    def test_continues_the_way_it_did_before(self):
        assert PromptLookup([1, 2, 3, 4, 5, 9, 1, 2, 3], ngram=3).guess(3) == [4, 5, 9]

    def test_uses_the_latest_match(self):
        assert PromptLookup([1, 2, 7, 1, 2, 8, 1, 2], ngram=2).guess(1) == [8]

    def test_no_match_means_no_guess(self):
        assert PromptLookup([1, 2, 3, 4, 5], ngram=2).guess(4) == []

    def test_short_prompt(self):
        assert PromptLookup([1], ngram=4).guess(4) == []

    def test_keeps_repeating_a_loop(self):
        assert PromptLookup([5, 6, 5, 6, 5, 6], ngram=2).guess(5) == [5, 6, 5, 6, 5]

    def test_sees_tokens_added_later(self):
        lookup = PromptLookup([1, 2, 3], ngram=2)
        lookup.add(1)
        assert lookup.guess(1) == []
        lookup.add(2)
        assert lookup.guess(1) == [3]


class TestSpeculativeDecoder:
    N = 60

    @pytest.fixture
    def model(self, tiny):
        return tiny.with_eos()

    def rig(self, monkeypatch, guess):
        monkeypatch.setattr(PromptLookup, "guess", guess)

    def right_guesses(self, monkeypatch, prompt, answer):
        full = prompt[0].tolist() + answer
        self.rig(monkeypatch, lambda lookup, n: full[len(lookup.tokens):len(lookup.tokens) + n])

    @pytest.mark.parametrize("seed", range(8))
    def test_same_tokens_as_greedy(self, model, seed):
        prompt = torch.randint(0, 256, (1, 6), generator=torch.Generator().manual_seed(seed))
        assert torch.equal(greedy_speculative(prompt, model.weights, model.cfg, self.N), model.cached(prompt, self.N))

    def test_right_guesses_save_steps(self, model, prompt, monkeypatch):
        answer = model.reply(prompt, self.N)
        self.right_guesses(monkeypatch, prompt, answer)
        decoder = model.speculative()
        assert list(decoder.stream(prompt, self.N)) == answer
        assert decoder.accepted == decoder.guessed
        # one from the prompt, one step of 4, then steps of 8
        assert decoder.steps == 1 + -(-(self.N - 5) // 8)

    def test_wrong_guesses_change_nothing(self, model, prompt, monkeypatch):
        answer = model.reply(prompt, self.N)
        full = prompt[0].tolist() + answer + [0] * 8
        self.rig(monkeypatch, lambda lookup, n: [(t + 1) % 256 for t in full[len(lookup.tokens):][:n]])
        decoder = model.speculative()
        assert list(decoder.stream(prompt, self.N)) == answer
        assert decoder.accepted == 0
        assert decoder.guessed > 0

    @pytest.mark.parametrize("right", [1, 2, 3])
    def test_keeps_only_the_right_part_of_a_guess(self, model, prompt, monkeypatch, right):
        answer = model.reply(prompt, self.N)
        full = prompt[0].tolist() + answer + [0] * 8

        def guess(lookup, n):
            ahead = full[len(lookup.tokens):][:n]
            return ahead[:right] + [(t + 1) % 256 for t in ahead[right:]]
        self.rig(monkeypatch, guess)
        decoder = model.speculative()
        assert list(decoder.stream(prompt, self.N)) == answer
        assert 0 < decoder.accepted < decoder.guessed

    @pytest.mark.parametrize("temperature, top_p", [(0.8, 0.9), (1.5, 1.0)])
    def test_sampling_matches_with_the_same_seed(self, model, temperature, top_p):
        prompt = torch.tensor([[5, 17, 200, 42] * 4])
        torch.manual_seed(0)
        plain = model.stream(prompt, self.N, temperature, top_p)
        torch.manual_seed(0)
        assert list(model.speculative(temperature, top_p).stream(prompt, self.N)) == plain

    @pytest.mark.parametrize("position", [0, 1])
    def test_stops_at_every_eos_id_inside_a_guess(self, model, prompt, monkeypatch, position):
        answer = model.reply(prompt, self.N)
        stop = next(i for i in range(3, self.N) if answer[i] not in answer[:i])
        eos = [259, 259]
        eos[position] = answer[stop]
        ending = model.with_eos(*eos)
        self.right_guesses(monkeypatch, prompt, answer)
        assert list(ending.speculative().stream(prompt, self.N)) == answer[:stop]

    @pytest.mark.parametrize("n", [-1, 0, 1, 2, 5, 9])
    def test_never_goes_past_the_limit(self, model, prompt, n, monkeypatch):
        answer = model.reply(prompt, self.N)
        self.right_guesses(monkeypatch, prompt, answer)
        assert list(model.speculative().stream(prompt, n)) == answer[:max(n, 0)]

    @pytest.mark.parametrize("widths", [(1,), (1, 8), (1, 2, 4)])
    def test_other_step_widths(self, model, prompt, widths):
        assert list(model.speculative(widths=widths).stream(prompt, self.N)) == model.reply(prompt, self.N)

    def test_guesses_more_after_a_hit_and_less_after_a_miss(self, model, prompt, monkeypatch):
        full = prompt[0].tolist() + model.reply(prompt, self.N)
        asked = []

        def guess(lookup, n):
            asked.append(n)
            hit = len(asked) == 1
            return full[len(lookup.tokens):][:n] if hit else [256] * n
        self.rig(monkeypatch, guess)
        list(model.speculative().stream(prompt, 20))
        assert asked[:4] == [3, 7, 3, 3]
