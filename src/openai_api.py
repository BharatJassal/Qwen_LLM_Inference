import json
import time
import uuid
from pathlib import Path
from typing import Annotated, Literal, Optional
from pydantic import AfterValidator, BaseModel, ConfigDict, Field
from src.config import MODEL_DIR

# download_model.py puts the 0.5B model in model/ and others in a folder with their own name
MODEL_NAME = "qwen2.5-0.5b-instruct" if MODEL_DIR == "model" else Path(MODEL_DIR).name.lower()
# far more than fits in the model, but small enough to tokenize quickly
MAX_CHARS = 100_000


def valid_unicode(text):
    text.encode("utf-8")
    return text


Text = Annotated[str, Field(max_length=MAX_CHARS), AfterValidator(valid_unicode)]


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: Text


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    # options this server does not support are errors instead of being ignored
    model_config = ConfigDict(extra="forbid")

    messages: list[Message] = Field(min_length=1, max_length=200)
    model: str = MODEL_NAME
    max_tokens: Optional[int] = Field(None, ge=1)
    max_completion_tokens: Optional[int] = Field(None, ge=1)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)
    stream: bool = False
    stream_options: Optional[StreamOptions] = None
    n: Literal[1] = 1
    stop: None = None
    user: Optional[str] = None

    def limit(self):
        return self.max_completion_tokens or self.max_tokens

    def wants_usage(self):
        return bool(self.stream_options and self.stream_options.include_usage)


def model_list():
    return {"object": "list", "data": [{"id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "qwen"}]}


def envelope(kind):
    return {"id": f"chatcmpl-{uuid.uuid4().hex}", "object": kind, "created": int(time.time()), "model": MODEL_NAME}


def usage(reply):
    return {"prompt_tokens": len(reply.prompt), "completion_tokens": reply.count,
            "total_tokens": len(reply.prompt) + reply.count}


def chat_response(reply, text):
    return {
        **envelope("chat.completion"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                     "finish_reason": reply.finish_reason}],
        "usage": usage(reply),
    }


async def chat_chunks(reply, pieces, with_usage=False):
    head = envelope("chat.completion.chunk")

    def event(delta, finish_reason=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return f"data: {json.dumps({**head, 'choices': [choice]})}\n\n"

    yield event({"role": "assistant", "content": ""})
    async for text in pieces:
        yield event({"content": text})
    yield event({}, reply.finish_reason)
    if with_usage:
        yield f"data: {json.dumps({**head, 'choices': [], 'usage': usage(reply)})}\n\n"
    yield "data: [DONE]\n\n"
