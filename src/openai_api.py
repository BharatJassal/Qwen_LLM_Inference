import json
import time
import uuid
from typing import Literal, Optional
from pydantic import BaseModel, Field

MODEL_NAME = "qwen2.5-0.5b-instruct"


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    model: str = MODEL_NAME
    max_tokens: Optional[int] = Field(None, ge=1)
    max_completion_tokens: Optional[int] = Field(None, ge=1)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    stream: bool = False
    # not supported, so asking for them is an error instead of being ignored
    n: Literal[1] = 1
    stop: None = None

    def limit(self):
        return self.max_completion_tokens or self.max_tokens


def model_list():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "qwen"}]}


def envelope(kind):
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": kind, "created": int(time.time()), "model": MODEL_NAME}


def chat_response(reply, text):
    return {
        **envelope("chat.completion"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": reply.finish_reason}],
        "usage": {"prompt_tokens": len(reply.prompt), "completion_tokens": reply.count,
                  "total_tokens": len(reply.prompt) + reply.count},
    }


def chat_chunks(reply, pieces):
    head = envelope("chat.completion.chunk")

    def event(delta, finish_reason=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return f"data: {json.dumps({**head, 'choices': [choice]})}\n\n"

    yield event({"role": "assistant", "content": ""})
    for text in pieces:
        yield event({"content": text})
    yield event({}, reply.finish_reason)
    yield "data: [DONE]\n\n"
