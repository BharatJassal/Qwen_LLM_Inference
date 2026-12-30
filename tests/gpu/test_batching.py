import time
from concurrent.futures import ThreadPoolExecutor
import pytest
from src import metrics
from src.batching import BatchEngine
from tests.base import Prompts


class TestBatchEngine:
    SLOTS = 4

    @pytest.fixture(scope="class")
    def engine(self, model):
        return BatchEngine(model.weights, model.cfg, slots=self.SLOTS)

    def wait_until_idle(self, engine, timeout=5):
        deadline = time.time() + timeout
        while engine.running and time.time() < deadline:
            time.sleep(0.05)
        return not engine.running

    def test_more_requests_than_slots_match_running_alone(self, engine, model, chat_ids):
        ids = [chat_ids(p) for p in Prompts.ALL]
        assert len(ids) > self.SLOTS
        with ThreadPoolExecutor(len(ids)) as pool:
            replies = list(pool.map(lambda x: list(engine.submit(x, 80, 0.0, 1.0)), ids))
        for prompt, x, reply in zip(Prompts.ALL, ids, replies):
            assert reply == model.reply(x, 80), prompt

    def test_requests_paused_for_memory_match_running_alone(self, model, chat_ids):
        ids = [chat_ids(p) for p in Prompts.ALL * 2]
        engine = BatchEngine(model.weights, model.cfg, slots=len(ids), max_len=512, cache_tokens=1024, reuse=False)
        before = metrics.pauses._value.get()
        with ThreadPoolExecutor(len(ids)) as pool:
            replies = list(pool.map(lambda x: list(engine.submit(x, 200, 0.0, 1.0)), ids))
        assert metrics.pauses._value.get() > before
        for x, reply in zip(ids, replies):
            assert reply == model.reply(x, 200)

    def test_request_that_cannot_fit_is_rejected(self, engine, chat_ids):
        with pytest.raises(ValueError):
            engine.submit(chat_ids(Prompts.FRANCE), 5000, 0.0, 1.0)

    def test_cancelled_requests_free_their_slots(self, engine, chat_ids):
        ids = chat_ids(Prompts.SUNSET)
        streams = [engine.submit(ids, 1500, 0.8, 0.9) for _ in range(self.SLOTS)]
        for s in streams:
            next(s)
            s.close()
        assert self.wait_until_idle(engine)
