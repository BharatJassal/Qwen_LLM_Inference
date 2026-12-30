import asyncio
import importlib
import json
import os
import subprocess
import sys
import threading
import time
import httpx
import openai
import pytest
import torch
import transformers
import uvicorn
from fastapi.testclient import TestClient
from src import config, loader
from src.batching import EngineStopped, QueueFull, Request
from tests.base import Prompts

REPLY = "Paris 👋"


class FakeEngine:
    def __init__(self, reply=REPLY, error=None):
        self.reply = reply
        self.error = error
        self.seen = []
        self.requests = []

    def submit(self, ids, max_tokens, temperature, top_p, out):
        if self.error:
            raise self.error
        settings = (max_tokens, temperature, top_p)
        self.seen.append(settings)
        req = Request(ids[0].tolist(), *settings, out)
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

    @pytest.mark.parametrize("body", ['{"prompt": "\\ud800"}', '{"prompt": "a", "temperature": NaN}',
                                      json.dumps({"prompt": "a" * 100_001})], ids=["half a character", "nan", "huge"])
    def test_input_that_breaks_things_is_rejected(self, client, engine, body):
        r = client.post("/generate", content=body, headers={"Content-Type": "application/json"})
        assert r.status_code == 422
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

    def test_stopped_engine_returns_503(self, client, engine):
        engine.error = EngineStopped("the engine stopped after an error")
        assert client.post("/generate", json={"prompt": Prompts.FRANCE}).status_code == 503


class TestDisconnect:
    """A real server and real connections, because the test client can not hang up."""

    CHAT = {"messages": [{"role": "user", "content": Prompts.SUNSET}], "max_tokens": 1900}
    PLAIN = {"prompt": Prompts.SUNSET, "max_tokens": 1900}
    CASES = [("/generate", PLAIN), ("/generate/stream", PLAIN),
             ("/v1/chat/completions", CHAT), ("/v1/chat/completions", {**CHAT, "stream": True})]

    @pytest.fixture
    def server(self, module, monkeypatch):
        monkeypatch.setattr(module.engine.config, "eos_token_ids", ())
        config = uvicorn.Config(module.app, port=0, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run)
        thread.start()
        self.wait(lambda: server.started)
        self.url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
        yield module.engine
        server.should_exit = True
        thread.join()

    def wait(self, condition, seconds=5):
        deadline = time.time() + seconds
        while not condition():
            assert time.time() < deadline, "timed out"
            time.sleep(0.005)

    @pytest.mark.parametrize("path, body", CASES, ids=["plain", "stream", "chat", "chat stream"])
    def test_leaving_frees_the_slot(self, server, path, body):
        leave = threading.Event()

        def visit():
            with httpx.Client(base_url=self.url, timeout=0.3) as client:
                try:
                    with client.stream("POST", path, json=body) as r:
                        for _ in r.iter_bytes():
                            if leave.is_set():
                                return
                except httpx.ReadTimeout:
                    pass
        visitor = threading.Thread(target=visit)
        visitor.start()
        self.wait(lambda: any(server.slots))
        req = next(r for r in server.slots if r)
        self.wait(lambda: req.count > 5)
        leave.set()
        visitor.join()
        self.wait(lambda: not any(server.slots), seconds=1)
        assert req.finish_reason == "cancelled"
        assert req.count < 1900

    def test_open_streams_do_not_block_the_server(self, server, monkeypatch):
        # nobody gets a token, so every stream just waits
        monkeypatch.setattr(server, "admit", lambda: time.sleep(0.01))
        monkeypatch.setattr(server, "max_waiting", 100)

        async def go():
            limits = httpx.Limits(max_connections=None)
            async with httpx.AsyncClient(base_url=self.url, limits=limits, timeout=10) as client:
                chats = [asyncio.create_task(client.post("/generate/stream", json=self.PLAIN)) for _ in range(80)]
                while len(server.waiting) < 80:
                    await asyncio.sleep(0.01)
                assert (await client.get("/", timeout=2)).status_code == 200
                for chat in chats:
                    chat.cancel()
                await asyncio.gather(*chats, return_exceptions=True)
        asyncio.run(go())
        self.wait(lambda: all(r.cancelled for r in server.waiting), seconds=2)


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

    @pytest.mark.parametrize("extra", [{"tools": []}, {"logprobs": True}, {"response_format": {"type": "json_object"}}], ids=str)
    def test_options_it_does_not_know_are_errors(self, chat, engine, extra):
        with pytest.raises(openai.UnprocessableEntityError):
            chat(**extra)

    def test_usage_at_the_end_of_a_stream(self, chat, engine):
        last = list(chat(stream=True, stream_options={"include_usage": True}))[-1]
        assert last.choices == []
        assert last.usage.completion_tokens == len(REPLY.encode("utf-8"))
        assert last.usage.total_tokens == last.usage.prompt_tokens + last.usage.completion_tokens

    @pytest.mark.parametrize("stream", [False, True])
    def test_finish_reason_says_when_a_reply_was_cut_off(self, chat, module, monkeypatch, stream):
        monkeypatch.setattr(module.engine.config, "eos_token_ids", ())
        r = chat(max_tokens=3, stream=stream)
        assert (list(r)[-1] if stream else r).choices[0].finish_reason == "length"

    @pytest.mark.parametrize("stream", [False, True])
    def test_settings_messages_and_finish_reason_are_passed_on(self, chat, module, engine, monkeypatch, stream):
        seen = []

        def template(messages, **options):
            seen.append((messages, options))
            return "prompt"
        monkeypatch.setattr(module.tok, "apply_chat_template", template)
        submit = engine.submit

        def cut_short(*args):
            req = submit(*args)
            req.finish_reason = "length"
            return req
        monkeypatch.setattr(engine, "submit", cut_short)
        reply = chat(stream=stream, max_tokens=9, temperature=0.3, top_p=0.5)
        last = list(reply)[-1] if stream else reply
        assert last.choices[0].finish_reason == "length"
        assert engine.seen == [(9, 0.3, 0.5)]
        assert seen == [(self.MESSAGES, {"tokenize": False, "add_generation_prompt": True})]

    @pytest.mark.parametrize("folder, name", [
        ("model", "qwen2.5-0.5b-instruct"), ("models/Qwen2.5-1.5B-Instruct", "qwen2.5-1.5b-instruct"),
    ])
    def test_model_name_follows_the_folder(self, folder, name):
        code = "from src.openai_api import MODEL_NAME; print(MODEL_NAME)"
        run = subprocess.run([sys.executable, "-c", code], env={**os.environ, "MODEL_DIR": folder},
                             capture_output=True, text=True, check=True)
        assert run.stdout.strip() == name

    def test_model_list(self, client):
        assert client.get("/v1/models").json()["data"][0]["id"] == "qwen2.5-0.5b-instruct"


class TestSettings:
    @pytest.fixture
    def load(self, module, monkeypatch):
        def load(**env):
            for name, value in env.items():
                monkeypatch.setenv(name, value)
            return importlib.reload(module).engine
        return load

    def test_environment_reaches_the_engine(self, load):
        engine = load(PREFILL_CHUNK="7", PREFIX_CACHE="false", MAX_WAITING="3")
        assert (engine.chunk, engine.reuse, engine.max_waiting) == (7, False, 3)

    @pytest.mark.parametrize("name", ["PREFILL_CHUNK", "MAX_WAITING"])
    def test_zero_is_refused_at_startup(self, load, name):
        with pytest.raises(ValueError):
            load(**{name: "0"})


class TestOperations:
    def test_chat_page_is_served(self, client):
        assert "app.js" in client.get("/ui/").text

    def test_health(self, client):
        assert client.get("/").json() == {"status": "alive"}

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
