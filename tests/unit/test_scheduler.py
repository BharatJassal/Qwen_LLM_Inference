from concurrent.futures import ThreadPoolExecutor
import pytest
import torch
from src import batching
from src.batching import BatchEngine, QueueFull, shared_prefix


class SteppedEngine(BatchEngine):
    def loop(self):
        pass

    def admit(self):
        if any(self.slots) or not self.waiting.empty():
            super().admit()

    def tick(self, n=1):
        for _ in range(n):
            self.admit()
            self.prefill()
            self.decode()

    def run(self, prompt, max_tokens=4):
        req = self.submit(prompt, max_tokens, 0.0, 1.0)
        while req.finish_reason is None:
            self.tick()
        return list(req)


def random_prompt(length, seed=0):
    return torch.randint(0, 256, (1, length), generator=torch.Generator().manual_seed(seed))


@pytest.fixture
def no_eos(tiny_fp32):
    return tiny_fp32.with_eos()


@pytest.fixture
def make(no_eos):
    def build(**options):
        return SteppedEngine(no_eos.weights, no_eos.cfg, **{"slots": 4, "max_len": 128, "chunk": 8, **options})
    return build


class TestOutput:
    @pytest.mark.parametrize("chunk", [1, 7, 256])
    @pytest.mark.parametrize("slots", [1, 3])
    def test_replies_match_running_alone(self, tiny, chunk, slots):
        model = tiny.with_eos()
        engine = BatchEngine(model.weights, model.cfg, slots=slots, max_len=128, chunk=chunk)
        shared = random_prompt(30)
        prompts = [torch.cat([shared[:, :4 * i], random_prompt(10 + i, seed=i)], dim=1) for i in range(1, 8)]
        with ThreadPoolExecutor(len(prompts)) as pool:
            replies = list(pool.map(lambda p: list(engine.submit(p, 20, 0.0, 1.0)), prompts))
        assert replies == [model.reply(p, 20) for p in prompts]

    def test_finish_reasons(self, make, no_eos):
        prompt = random_prompt(10)
        engine = make()
        req = engine.submit(prompt, 3, 0.0, 1.0)
        engine.tick(5)
        assert (len(list(req)), req.finish_reason) == (3, "length")
        engine.config = no_eos.with_eos(no_eos.reply(prompt, 1)[0]).cfg
        req = engine.submit(prompt, 3, 0.0, 1.0)
        engine.tick(5)
        assert (list(req), req.finish_reason) == ([], "stop")


class TestChunkedPrefill:
    def test_a_long_prompt_does_not_stall_other_requests(self, make):
        engine = make(chunk=8)
        short = engine.submit(random_prompt(5), 50, 0.0, 1.0)
        engine.tick()
        long = engine.submit(random_prompt(64, seed=1), 5, 0.0, 1.0)
        before = short.count
        engine.tick(7)
        assert short.count == before + 7
        assert long.count == 0
        engine.tick()
        assert long.count >= 1

    @pytest.mark.parametrize("earlier", [[50, 50, 50], [6, 50]], ids=["unused slot", "reused slot"])
    def test_other_requests_do_not_write_into_a_prompt_being_loaded(self, make, no_eos, earlier):
        engine = make(chunk=8, reuse=False)
        for seed, max_tokens in enumerate(earlier):
            engine.submit(random_prompt(5, seed=seed), max_tokens, 0.0, 1.0)
            engine.tick(4)
        prompt = random_prompt(64, seed=9)
        long = engine.submit(prompt, 5, 0.0, 1.0)
        engine.tick(15)
        assert list(long) == no_eos.reply(prompt, 5)

    def test_prompts_are_finished_in_order_of_arrival(self, make):
        engine = make(chunk=8)
        first, second = (engine.submit(random_prompt(16, seed=s), 5, 0.0, 1.0) for s in range(2))
        engine.tick(2)
        assert first.count > 0 and second.count == 0


class TestPrefixCache:
    def reused(self, engine, prompt):
        req = engine.submit(prompt, 4, 0.0, 1.0)
        engine.admit()
        n = len(engine.tokens[engine.slots.index(req)])
        while req.finish_reason is None:
            engine.tick()
        return n

    @pytest.mark.parametrize("a, b, n", [([], [1], 0), ([1, 2], [1, 2, 3], 2), ([1, 9], [1, 2], 1), ([5], [6], 0)])
    def test_shared_prefix(self, a, b, n):
        assert shared_prefix(a, b) == n

    def test_same_prompt_only_recomputes_the_last_token(self, make):
        engine, prompt = make(), random_prompt(20)
        first = engine.run(prompt)
        assert self.reused(engine, prompt) == 19
        assert engine.run(prompt) == first

    def test_next_turn_of_a_chat_reuses_the_reply(self, make):
        engine, prompt = make(), random_prompt(20)
        reply = torch.tensor([engine.run(prompt, 6)])
        follow_up = torch.cat([prompt, reply, random_prompt(5, seed=1)], dim=1)
        # the last token of a reply is never fed back, so its keys and values don't exist
        assert self.reused(engine, follow_up) == 25

    def test_two_alternating_chats_both_stay_cached(self, make):
        engine, a, b = make(), random_prompt(20, seed=1), random_prompt(20, seed=2)
        assert [self.reused(engine, p) for p in (a, b, a, b)] == [0, 0, 19, 19]

    def test_can_be_turned_off(self, make):
        engine, prompt = make(reuse=False), random_prompt(20)
        engine.run(prompt)
        assert self.reused(engine, prompt) == 0


class TestLimits:
    @pytest.mark.parametrize("length, max_tokens", [(0, 5), (100, 29), (5, 500)])
    def test_requests_that_cannot_fit_are_rejected(self, make, length, max_tokens):
        with pytest.raises(ValueError):
            make().submit(random_prompt(length), max_tokens, 0.0, 1.0)

    def test_a_request_that_fills_the_slot_exactly(self, make, no_eos):
        prompt = random_prompt(100)
        assert make().run(prompt, 28) == no_eos.reply(prompt, 28)

    def test_full_queue_is_refused(self, make):
        engine = make(max_waiting=2)
        for _ in range(2):
            engine.submit(random_prompt(5), 5, 0.0, 1.0)
        with pytest.raises(QueueFull):
            engine.submit(random_prompt(5), 5, 0.0, 1.0)

    @pytest.mark.parametrize("ticks", [1, 5], ids=["during prefill", "during decode"])
    def test_cancelled_request_frees_its_slot(self, make, ticks):
        engine = make(chunk=8)
        req = engine.submit(random_prompt(20), 50, 0.0, 1.0)
        engine.tick(ticks)
        assert any(engine.slots)
        req.close()
        engine.tick()
        assert not any(engine.slots)
        assert req.finish_reason == "cancelled"

    def test_a_failed_step_reaches_the_client_and_the_engine_recovers(self, make, no_eos, monkeypatch):
        engine, prompt = make(), random_prompt(10)

        def out_of_memory(*args, **kwargs):
            raise RuntimeError("CUDA out of memory")
        with monkeypatch.context() as m:
            m.setattr(batching, "forward", out_of_memory)
            req = engine.submit(prompt, 5, 0.0, 1.0)
            engine.tick()
            with pytest.raises(RuntimeError, match="out of memory"):
                next(req)
        assert engine.run(prompt, 5) == no_eos.reply(prompt, 5)
