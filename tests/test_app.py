from fastapi.testclient import TestClient
from src.app import app, MAX_LEN

client = TestClient(app)

bad = [
    {"prompt": ""},
    {"prompt": "hi", "max_tokens": 0},
    {"prompt": "hi", "max_tokens": MAX_LEN + 1},
    {"prompt": "hi", "temperature": -1},
    {"prompt": "hi", "top_p": 0},
    {"prompt": "hi", "top_p": 1.5},
]
for body in bad:
    for path in ("/generate", "/generate/stream"):
        r = client.post(path, json=body)
        assert r.status_code == 422, f"{path} accepted {body}: {r.status_code}"
print("invalid requests rejected")

# fits max_tokens alone, but not with the prompt
r = client.post("/generate", json={"prompt": "hi " * 300, "max_tokens": MAX_LEN - 10})
assert r.status_code == 400, r.status_code
print("over-long prompt rejected:", r.json()["detail"])

# greedy, so the streamed and plain replies are the same text
body = {"prompt": "Reply with only these emoji, repeated three times: 👋🚀🔥", "max_tokens": 40, "temperature": 0}
streamed = client.post("/generate/stream", json=body).content.decode("utf-8")
plain = client.post("/generate", json=body).json()["text"]
print(ascii(streamed))
assert "�" not in streamed, "partial character in stream"
assert any(e in streamed for e in "👋🚀🔥"), "expected emoji in the reply"
assert streamed == plain, "streamed text differs from /generate"
print("App Pass.")
