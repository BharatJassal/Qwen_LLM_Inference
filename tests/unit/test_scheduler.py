import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import pytest
import torch
from src import batching, metrics
from src.batching import BatchEngine, EngineStopped, QueueFull, Request, shared_prefix
from src.paging import PAGE


class SteppedEngine(BatchEngine):
    def loop(self):
        pass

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

    @pytest.mark.parametrize("temperature, top_p, expected", [(0.0, 1.0, {1}), (1.0, 0.7, {1, 3}), (1.0, 1.0, {0, 1, 2, 3})])
    def test_each_request_uses_its_own_sampling_settings(self, temperature, top_p, expected):
        torch.manual_seed(0)
        logits = torch.tensor([0.15, 0.5, 0.05, 0.3]).log()
        req = Request([1], 5, temperature, top_p)
        assert {req.pick(logits).item() for _ in range(300)} == expected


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

    def test_the_oldest_prompt_is_loaded_first(self, make):
        engine = make(chunk=8)
        quick = engine.submit(random_prompt(5), 4, 0.0, 1.0)
        engine.tick()
        older = engine.submit(random_prompt(40, seed=1), 5, 0.0, 1.0)
        engine.tick(2)
        assert quick.finish_reason == "length"
        newer = engine.submit(random_prompt(16, seed=2), 5, 0.0, 1.0)
        engine.admit()
        assert engine.running == [older, newer]
        engine.tick(3)
        assert older.count > 0 and newer.count == 0


class TestPrefixCache:
    def reused(self, engine, prompt):
        req = engine.submit(prompt, 4, 0.0, 1.0)
        engine.admit()
        n = len(req.held.tokens)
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

    def test_replies_stay_right_when_chats_take_turns(self, make, no_eos):
        engine = make(slots=2)
        a, b = random_prompt(20, seed=1), random_prompt(20, seed=2)
        for prompt in (a, b, a, b, torch.cat([b, a], dim=1), a):
            assert engine.run(prompt) == no_eos.reply(prompt, 4)

    def test_the_oldest_chat_is_forgotten_first(self, make):
        # three pages: a, b, and a copy of a for its second turn
        engine = make(max_len=64, cache_tokens=192)
        a, b, c = (random_prompt(20, seed=s) for s in range(3))
        assert [self.reused(engine, p) for p in (a, b, a, c, a, b)] == [0, 0, 19, 0, 19, 0]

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
        assert engine.running
        req.close()
        engine.tick()
        assert not engine.running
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

    def test_a_failed_decode_step_reaches_every_client_and_the_engine_recovers(self, make, no_eos, monkeypatch):
        engine, prompt = make(), random_prompt(10)
        reqs = [engine.submit(random_prompt(5, seed=s), 20, 0.0, 1.0) for s in range(2)]
        engine.tick(3)

        def out_of_memory():
            raise RuntimeError("CUDA out of memory")
        with monkeypatch.context() as m:
            m.setattr(engine, "steps", {b: out_of_memory for b in engine.sizes})
            engine.tick()
        for req in reqs:
            assert req.finish_reason == "error"
            with pytest.raises(RuntimeError, match="out of memory"):
                list(req)
        assert engine.run(prompt, 5) == no_eos.reply(prompt, 5)


class TestFailures:
    def test_one_bad_request_does_not_touch_the_others(self, make, no_eos, monkeypatch):
        engine, prompt = make(), random_prompt(10)
        good, bad = (engine.submit(prompt, 6, 0.0, 1.0) for _ in range(2))
        engine.tick(3)

        def broken(logits):
            raise RuntimeError("no such token")
        monkeypatch.setattr(bad, "pick", broken)
        engine.tick(10)
        assert (list(good), good.finish_reason) == (no_eos.reply(prompt, 6), "length")
        assert bad.finish_reason == "error"

    @pytest.mark.filterwarnings("error")
    def test_nobody_hangs_when_the_engine_dies(self, no_eos, monkeypatch):
        engine = BatchEngine(no_eos.weights, no_eos.cfg, slots=1, max_len=128)

        def broken():
            raise RuntimeError("device lost")
        monkeypatch.setattr(engine, "decode", broken)
        running, waiting = (engine.submit(random_prompt(5), 50, 0.0, 1.0) for _ in range(2))
        for req in (running, waiting):
            with pytest.raises(RuntimeError, match="device lost"):
                list(req)
        with pytest.raises(EngineStopped):
            engine.submit(random_prompt(5), 5, 0.0, 1.0)

    def test_tiny_temperature_is_greedy(self, make, no_eos):
        prompt = random_prompt(10)
        engine = make()
        req = engine.submit(prompt, 5, 1e-40, 0.9)
        engine.tick(6)
        assert list(req) == no_eos.reply(prompt, 5)


class TestLeaving:
    def test_while_waiting(self, make):
        engine = make(slots=1, max_waiting=1)
        engine.submit(random_prompt(5), 50, 0.0, 1.0)
        engine.tick()
        req = engine.submit(random_prompt(5), 50, 0.0, 1.0)
        req.close()
        assert list(req) == []
        # its place in the queue is free right away
        engine.submit(random_prompt(5), 50, 0.0, 1.0)
        assert req.finish_reason == "cancelled"

    def test_a_waiting_request_never_runs(self, make):
        engine = make(slots=1)
        running = engine.submit(random_prompt(5), 3, 0.0, 1.0)
        engine.tick()
        waiting = engine.submit(random_prompt(5, seed=1), 3, 0.0, 1.0)
        after = engine.submit(random_prompt(5, seed=2), 3, 0.0, 1.0)
        waiting.close()
        engine.tick(8)
        assert running.finish_reason == after.finish_reason == "length"
        assert waiting.count == 0 and engine.finished[-1].tokens[:5] == after.prompt

    def test_while_another_prompt_is_loading(self, make):
        engine = make(chunk=1)
        first, second = (engine.submit(random_prompt(50, seed=s), 5, 0.0, 1.0) for s in range(2))
        engine.tick()
        second.close()
        engine.tick()
        assert second.finish_reason == "cancelled"
        assert first.finish_reason is None

    def test_wakes_a_reader(self, make):
        req = make().submit(random_prompt(5), 5, 0.0, 1.0)
        with ThreadPoolExecutor(1) as pool:
            reader = pool.submit(list, req)
            req.close()
            assert reader.result(timeout=5) == []


class TestSharedMemory:
    def settle(self, engine, reqs, ticks=2000):
        for _ in range(ticks):
            if all(r.finish_reason for r in reqs):
                return
            engine.tick()
            self.check(engine)
        raise AssertionError("some requests never finished")

    def check(self, engine):
        """Every page is free or counted once per holder, and only full pages are shared."""
        holders = [r.held for r in (*engine.running, *engine.paused)] + engine.finished
        users = Counter(p for held in holders for p in held.pages)
        assert users == {p: n for p, n in enumerate(engine.cache.users) if n}
        assert sorted([*users, *engine.cache.free]) == list(range(1, engine.cache.count + 1))
        for held in holders:
            assert all(users[p] == 1 for p in held.pages[len(held.tokens) // PAGE:])

    def test_short_requests_fit_where_only_two_full_ones_would(self, make, no_eos):
        engine = make(slots=8, max_len=512, cache_tokens=1024)
        prompts = [random_prompt(20, seed=s) for s in range(8)]
        reqs = [engine.submit(p, 40, 0.0, 1.0) for p in prompts]
        engine.tick(12)
        assert len(engine.running) == 8
        self.settle(engine, reqs)
        assert [list(r) for r in reqs] == [no_eos.reply(p, 40) for p in prompts]

    def test_asking_for_a_long_reply_takes_no_memory_until_it_is_written(self, make):
        engine = make(max_len=512, cache_tokens=512)
        for s in range(4):
            engine.submit(random_prompt(20, seed=s), 492, 0.0, 1.0)
        engine.tick(8)
        assert len(engine.running) == 4

    @pytest.mark.parametrize("reuse", [True, False])
    @pytest.mark.parametrize("width", [1, 3, 8])
    def test_replies_stay_the_same_when_memory_runs_out(self, tiny, reuse, width):
        model = tiny.with_eos()
        engine = SteppedEngine(model.weights, model.cfg, slots=6, max_len=256, chunk=50, cache_tokens=320,
                               reuse=reuse, width=width)
        shared = random_prompt(100, seed=50)
        prompts = [torch.cat([shared[:, :20 * i], random_prompt(10 + i, seed=i)], dim=1) for i in range(6)]
        before = metrics.pauses._value.get()
        reqs = [engine.submit(p, 90, 0.0, 1.0) for p in prompts]
        self.settle(engine, reqs)
        assert metrics.pauses._value.get() > before
        assert [list(r) for r in reqs] == [model.reply(p, 90) for p in prompts]

    def test_random_traffic_never_leaks_or_hangs(self, make, no_eos):
        rng = random.Random(0)
        engine = make(slots=5, max_len=192, cache_tokens=256, chunk=40)
        stems = [random_prompt(150, seed=s) for s in range(3)]
        kept, left = [], []
        for i in range(60):
            prompt = torch.cat([rng.choice(stems)[:, :rng.randint(0, 130)], random_prompt(rng.randint(1, 10), seed=i)], dim=1)
            req = engine.submit(prompt, rng.randint(1, 50), 0.0, 1.0)
            (left if rng.random() < 0.2 else kept).append((prompt, req))
            for _ in range(rng.randint(0, 12)):
                engine.tick()
                self.check(engine)
            if left and rng.random() < 0.5:
                rng.choice(left)[1].close()
        for _, req in left:
            req.close()
        self.settle(engine, [r for _, r in kept + left])
        for prompt, req in kept:
            assert list(req) == no_eos.reply(prompt, req.max_tokens)

    def test_the_oldest_request_is_never_paused(self, make):
        engine = make(slots=2, max_len=256, cache_tokens=256)
        old, new = (engine.submit(random_prompt(60, seed=s), 190, 0.0, 1.0) for s in range(2))
        while not engine.paused:
            engine.tick()
        assert (engine.running, engine.paused) == ([old], [new])
        late = engine.submit(random_prompt(5, seed=2), 5, 0.0, 1.0)
        engine.tick(3)
        # nobody overtakes a paused request
        assert late.count == 0
        self.settle(engine, [old, new, late])

    def test_leaving_while_paused(self, make):
        engine = make(slots=2, max_len=256, cache_tokens=256)
        old, new = (engine.submit(random_prompt(60, seed=s), 190, 0.0, 1.0) for s in range(2))
        while not engine.paused:
            engine.tick()
        new.close()
        engine.tick()
        assert new.finish_reason == "cancelled" and new.saved is None
        self.settle(engine, [old])

    def test_two_requests_with_the_same_start_share_its_pages(self, make, no_eos):
        engine = make(slots=2, max_len=256, chunk=256)
        start = random_prompt(150)
        prompts = [torch.cat([start, random_prompt(5, seed=s)], dim=1) for s in (1, 2)]
        reqs = [engine.submit(prompts[0], 20, 0.0, 1.0)]
        engine.tick()
        reqs.append(engine.submit(prompts[1], 20, 0.0, 1.0))
        engine.tick()
        a, b = (r.held.pages for r in reqs)
        assert a[:2] == b[:2] and not set(a[2:]) & set(b[2:])
        self.settle(engine, reqs)
        assert [list(r) for r in reqs] == [no_eos.reply(p, 20) for p in prompts]

    def test_the_cache_must_hold_the_longest_request(self, make):
        with pytest.raises(ValueError):
            make(max_len=128, cache_tokens=64)
