import pytest
import torch
from benchmark.bench_break_even import Components, Decoder, compare, engine_setup, flips, step_times
from benchmark.speculation_model import WIDTHS, Published, StepCost, replay, speedup, verdict
from src import layers
from src.speculative import SpeculativeDecoder

NONE = dict.fromkeys(WIDTHS, 0.0)


class Watched(SpeculativeDecoder):
    def check(self, tokens, start):
        self.taken = getattr(self, "taken", []) + [next(w for w in self.widths if w >= len(tokens))]
        return super().check(tokens, start)


class TestReplay:
    N = 60

    def both(self, model, prompt, widths, n):
        decoder = Watched(model.weights, model.cfg, widths=widths)
        reply = list(decoder.stream(prompt, n))
        return getattr(decoder, "taken", []), replay(prompt[0].tolist(), reply, len(reply) < n, widths, n)

    @pytest.mark.parametrize("widths", [(1,), (1, 4), (1, 4, 8), (1, 2, 4, 8)])
    @pytest.mark.parametrize("seed", range(4))
    def test_takes_the_same_steps_as_the_decoder(self, tiny, widths, seed):
        block = torch.randint(0, 256, (1, 6), generator=torch.Generator().manual_seed(seed))
        for n in (1, 2, self.N):
            taken, replayed = self.both(tiny.with_eos(), block.repeat(1, 3), widths, n)
            assert replayed == taken

    def test_a_reply_that_loops_uses_wide_steps(self, tiny, prompt):
        taken, _ = self.both(tiny.with_eos(), prompt, (1, 4, 8), 200)
        if len(taken) == 199:
            pytest.skip("this tiny model never repeats itself")
        assert 8 in taken

    def test_takes_the_same_steps_when_the_model_stops(self, tiny, prompt):
        reply = tiny.with_eos().reply(prompt, self.N)
        for eos in list(dict.fromkeys(reply))[1:]:
            taken, replayed = self.both(tiny.with_eos(eos), prompt, (1, 4, 8), self.N)
            assert replayed == taken

    def test_a_cut_off_reply_is_an_error(self):
        with pytest.raises(AssertionError, match="reach the limit"):
            replay([1, 2], [3, 4], False, (1, 4), 10)


class TestStepCost:
    def test_adds_the_extras(self):
        cost = StepCost(2.0, {**NONE, 8: 3.0}, {**NONE, 8: 1.0}, {**NONE, 8: 0.5})
        assert cost(1) == 2.0
        assert cost(8) == 6.5
        assert cost.break_even(8) == 3.25

    def test_idle_time_hides_layer_work_but_not_the_output_layer(self):
        cost = StepCost(10.0, {**NONE, 4: 2.0, 8: 7.0}, {**NONE, 4: 1.0, 8: 1.0}, NONE, idle=5.0)
        assert cost(4) == 11.0
        assert cost(8) == 13.0

    def test_speedup_by_hand(self):
        cost = StepCost(1.0, {**NONE, 4: 1.0}, NONE, NONE)
        assert speedup(cost, [4, 4, 1], 10) == 2.0

    @pytest.mark.parametrize("ratio, call", [(1.2, "faster"), (1.1, "too close"), (0.9, "too close"), (0.8, "slower")])
    def test_small_differences_are_not_a_call(self, ratio, call):
        assert verdict(ratio) == call


class TestPublished:
    def test_matches_the_older_graph_step(self):
        one, predicted, measured = Published.held_out()
        assert predicted == pytest.approx(measured, rel=0.03)
        assert predicted - one == pytest.approx(measured - one, rel=0.1)

    def test_every_speedup_raises_the_break_even(self):
        bars = [Published.cost(s).break_even(8) for s in list(Published.SETUPS)[:4]]
        assert bars == sorted(bars)

    @pytest.mark.parametrize("setup", Published.SETUPS)
    def test_wider_steps_never_cost_less(self, setup):
        costs = [Published.cost(setup)(w) for w in WIDTHS]
        assert costs == sorted(costs)


class TestBench:
    def test_setup_is_restored_after_an_error(self):
        with pytest.raises(RuntimeError):
            with engine_setup(False, False):
                assert not layers.USE_SMALL_KERNELS and not layers.USE_ATTENTION_KERNEL
                raise RuntimeError
        assert layers.USE_SMALL_KERNELS and layers.USE_ATTENTION_KERNEL

    def test_early_graph_capture_does_not_change_the_reply(self, tiny, prompt):
        model = tiny.with_eos()
        assert list(Decoder(model.weights, model.cfg).stream(prompt, 40)) == model.reply(prompt, 40)

    def test_compare_returns_the_greedy_reply(self, tiny, prompt, capsys):
        model = tiny.with_eos()
        reply, ratio = compare(model.weights, model.cfg, False, prompt, 20, (1, 4, 8), 1)
        assert reply == model.reply(prompt, 20)
        assert ratio > 0
        assert "WARNING" not in capsys.readouterr().out

    def test_components_count_every_layer_once(self, tiny):
        calls = iter(range(1000))
        layer, output, attention = Components(tiny.cfg, timer=lambda fn: (fn(), 1000.0 * next(calls))[1]).measure(tiny.weights)
        # the fake timer goes up by 1 ms per call and there are 4 matmuls per layer
        assert layer == {1: 0, 2: 8, 4: 16, 8: 24}
        assert output == {1: 0, 2: 1, 4: 2, 8: 3}
        assert attention == {1: 0, 2: 2, 4: 4, 8: 6}

    def test_step_times_cover_every_width(self, tiny):
        assert set(step_times(tiny.weights, tiny.cfg, False, reps=2)) == set(WIDTHS)

    def test_flips_need_both_directions(self):
        measured = {("slow", "a"): 1.2, ("fast", "a"): 0.9, ("slow", "b"): 1.2, ("fast", "b"): 1.1,
                    ("slow", "c"): 1.01, ("fast", "c"): 0.5}
        assert flips(measured) == ["a"]
