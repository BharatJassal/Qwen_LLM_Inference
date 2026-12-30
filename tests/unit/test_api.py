import importlib
import sys
import pytest
import torch
import transformers
from fastapi.testclient import TestClient
from src import config, loader
from tests.base import Prompts


class TestAPI:
    @pytest.fixture(autouse=True)
    def fake_app(self, monkeypatch, tiny_fp32, byte_tok):
        # src.app loads the model on import, so the loaders are swapped first
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: byte_tok)
        monkeypatch.setattr(loader, "load_weights", lambda *a, **k: tiny_fp32.weights)
        monkeypatch.setattr(config.ModelConfig, "from_json", lambda *a, **k: tiny_fp32.cfg)
        monkeypatch.delitem(sys.modules, "src.app", raising=False)
        self.module = importlib.import_module("src.app")
        self.client = TestClient(self.module.app)
        yield
        sys.modules.pop("src.app", None)

    def post(self, path="/generate", prompt=Prompts.FRANCE, **settings):
        return self.client.post(path, json={"prompt": prompt, **settings})

    def test_health(self):
        assert self.client.get("/").json() == {"status": "alive"}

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
    def test_invalid_requests_are_rejected(self, path, bad):
        assert self.post(path, **bad).status_code == 422

    @pytest.mark.parametrize("path", ["/generate", "/generate/stream"])
    def test_prompt_plus_reply_must_fit(self, path):
        r = self.post(path, prompt="x" * 100, max_tokens=2000)
        assert r.status_code == 400
        assert "2048" in r.json()["detail"]

    def test_streamed_and_plain_replies_match(self, monkeypatch):
        reply = "Paris 👋"
        monkeypatch.setattr(self.module, "stream_sample", lambda *a: iter(reply.encode("utf-8")))
        assert self.post().json() == {"text": reply}
        assert self.post("/generate/stream").content.decode("utf-8") == reply

    def test_settings_reach_the_sampler(self, monkeypatch):
        seen = []

        def fake_sample(ids, weights, cfg, *settings):
            seen.append(settings)
            return iter([])
        monkeypatch.setattr(self.module, "stream_sample", fake_sample)
        self.post(max_tokens=7, temperature=0.3, top_p=0.5)
        assert seen == [(7, 0.3, 0.5)]

    def test_generates_with_the_model(self):
        r = self.post(max_tokens=5, temperature=0)
        assert r.status_code == 200
        assert isinstance(r.json()["text"], str)
