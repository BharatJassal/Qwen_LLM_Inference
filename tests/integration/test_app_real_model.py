import pytest
from fastapi.testclient import TestClient
from tests.base import Prompts


class TestApp:
    @pytest.fixture(scope="class")
    def client(self):
        from src.app import app
        return TestClient(app)

    @pytest.mark.parametrize("prompt", [Prompts.FRANCE, Prompts.THREADS])
    def test_streamed_and_plain_replies_match(self, client, prompt):
        body = {"prompt": prompt, "max_tokens": 40, "temperature": 0}
        plain = client.post("/generate", json=body).json()["text"]
        assert plain
        assert client.post("/generate/stream", json=body).content.decode("utf-8") == plain

    def test_prompt_plus_reply_must_fit(self, client):
        body = {"prompt": Prompts.KV_CACHE * 50, "max_tokens": 2000}
        assert client.post("/generate", json=body).status_code == 400
