import importlib
import json
import sys
import openai
import pytest
import torch
import transformers
from fastapi.testclient import TestClient
from src import config, loader
from src.batching import QueueFull, Request
from tests.base import Prompts

REPLY = "Paris 👋"


class FakeEngine:
    def __init__(self, reply=REPLY, error=None):
        self.reply = reply
        self.error = error
        self.seen = []
        self.requests = []

    def submit(self, ids, *settings):
        if self.error:
            raise self.error
        self.seen.append(settings)
        req = Request(ids[0].tolist(), *settings)
        for token in self.reply.encode("utf-8"):
            req.send(token)
        req.finish_reason = "stop"
        req.out.put(None)
        self.requests.append(req)
        return req


@pytest.fixture
def module(monkeypatch, tiny_fp32, byte_tok):
    # src.app loads the model on import, so the loaders are swapped first
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: byte_tok)
    monkeypatch.setattr(loader, "load_weights", lambda *a, **k: tiny_fp32.weights)
    monkeypatch.setattr(config.ModelConfig, "from_json", lambda *a, **k: tiny_fp32.cfg)
    monkeypatch.delitem(sys.modules, "src.app", raising=False)
    yield importlib.import_module("src.app")
    sys.modules.pop("src.app", None)


@pytest.fixture
def client(module):
    return TestClient(module.app)


@pytest.fixture
def engine(module, monkeypatch):
    fake = FakeEngine()
    monkeypatch.setattr(module, "engine", fake)
    return fake


class TestGenerate:
    def post(self, client, path="/generate", prompt=Prompts.FRANCE, **settings):
        return client.post(path, json={"prompt": prompt, **settings})

    @pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
    @pytest.mark.parametrize("bad", [
        {"prompt": None},
        {"prompt": ""},
        {"max_tokens": 0},
        {"max_tokens": 2049},
        {"temperature": -1},
        {"top_p": 0},
        {"top_p": 1.5},
    ], ids=str)
    def test_invalid_requests_are_rejected(self, client, engine, path, bad):
        assert self.post(client, path, **bad).status_code == 422
        assert engine.seen == []

    @pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
    def test_prompt_plus_reply_must_fit(self, client, path):
        r = self.post(client, path, prompt="x" * 100, max_tokens=2000)
        assert r.status_code == 400
        assert "2048" in r.json()["detail"]

    def test_streamed_and_plain_replies_match(self, client, engine):
        assert self.post(client).json() == {"text": REPLY}
        assert self.post(client, "/generate/stream").content.decode("utf-8") == REPLY

    def test_settings_reach_the_engine(self, client, engine):
        self.post(client, max_tokens=7, temperature=0.3, top_p=0.5)
        assert engine.seen == [(7, 0.3, 0.5)]

    def test_generates_with_the_model(self, client):
        plain = self.post(client, max_tokens=20, temperature=0)
        streamed = self.post(client, "/generate/stream", max_tokens=20, temperature=0)
        assert plain.status_code == 200
        assert plain.json()["text"] == streamed.content.decode("utf-8")


class TestOverload:
    @pytest.mark.parametrize("path, body", [
        ("/generate", {"prompt": Prompts.FRANCE}),
        ("/generate/stream", {"prompt": Prompts.FRANCE}),
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": Prompts.FRANCE}]}),
    ])
    def test_full_queue_returns_429(self, client, engine, path, body):
        engine.error = QueueFull("64 requests are already waiting")
        r = client.post(path, json=body)
        assert r.status_code == 429
        assert r.headers["retry-after"] == "1"


class TestOpenAI:
    MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": Prompts.FRANCE}]

    @pytest.fixture
    def chat(self, client):
        sdk = openai.OpenAI(api_key="unused", base_url="http://testserver/v1", http_client=client, max_retries=0)

        def create(**options):
            return sdk.chat.completions.create(**{"model": "qwen", "messages": self.MESSAGES, **options})
        return create

    def test_reply(self, chat, engine):
        r = chat()
        assert r.choices[0].message.content == REPLY
        assert r.choices[0].finish_reason == "stop"
        assert r.usage.prompt_tokens == len("Be brief." + Prompts.FRANCE)
        assert r.usage.completion_tokens == len(REPLY.encode("utf-8"))

    def test_stream(self, chat, engine):
        chunks = [c.choices[0] for c in chat(stream=True)]
        assert "".join(c.delta.content or "" for c in chunks) == REPLY
        assert [c.finish_reason for c in chunks if c.finish_reason] == ["stop"]
        assert len(chunks) > 3

    def test_stream_ends_with_done(self, client, engine):
        body = client.post("/v1/chat/completions", json={"messages": self.MESSAGES, "stream": True}).text
        events = body.strip().split("\n\n")
        assert events[-1] == "data: [DONE]"
        assert all(json.loads(e.removeprefix("data: ")) for e in events[:-1])

    @pytest.mark.parametrize("options, limit", [
        ({"max_tokens": 5}, 5),
        ({"max_completion_tokens": 6}, 6),
        ({}, 2048 - len("Be brief." + Prompts.FRANCE)),
    ], ids=str)
    def test_token_limit(self, chat, engine, options, limit):
        chat(**options)
        assert engine.seen[0][0] == limit

    @pytest.mark.parametrize("options", [{"n": 2}, {"stop": "."}, {"messages": []}, {"temperature": 3}], ids=str)
    def test_unsupported_options_are_errors(self, chat, engine, options):
        with pytest.raises(openai.UnprocessableEntityError):
            chat(**options)

    def test_model_list(self, client):
        assert client.get("/v1/models").json()["data"][0]["id"] == "qwen2.5-0.5b-instruct"


class TestOperations:
    def test_health(self, client):
        assert client.get("/").json() == {"status": "alive"}

    def test_reply_is_closed_when_the_stream_ends(self, module, engine):
        pieces = module.text_pieces(engine.submit(torch.tensor([[1]]), 5, 0.0, 1.0))
        next(pieces)
        pieces.close()
        assert engine.requests[0].cancelled

    def test_metrics_count_requests_and_tokens(self, client):
        def read():
            lines = client.get("/metrics").text.splitlines()
            return {k: float(v) for k, v in (line.rsplit(" ", 1) for line in lines if not line.startswith("#"))}
        before = read()
        client.post("/generate", json={"prompt": Prompts.FRANCE, "max_tokens": 5, "temperature": 0})
        after = read()

        def change(name):
            return after[name] - before.get(name, 0)
        tokens = change("qwen_generated_tokens_total")
        assert 1 <= tokens <= 5
        assert change("qwen_time_to_first_token_seconds_count") == 1
        assert change("qwen_inter_token_seconds_count") == tokens - 1
        assert change('qwen_prompt_tokens_total{source="computed"}') == len(Prompts.FRANCE)
        assert after["qwen_requests_running"] == after["qwen_requests_waiting"] == 0
