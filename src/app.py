import asyncio
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
import torch
from transformers import AutoTokenizer
from src import kernels
from src.batching import AsyncQueue, BatchEngine, EngineStopped, QueueFull
from src.config import ModelConfig
from src.detokenize import TextStream
from src.loader import load_weights
from src.openai_api import ChatRequest, Text, chat_chunks, chat_response, model_list
from src.quantize import quantize_model

MODEL_DIR = "model"
MAX_LEN = 2048
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
weights = load_weights(f"{MODEL_DIR}/model.safetensors", device)
# without the kernel INT8 is slower than FP32
use_int8 = kernels.available()
if use_int8:
    weights = quantize_model(weights)
cfg = ModelConfig.from_json(f"{MODEL_DIR}/config.json")
engine = BatchEngine(weights, cfg, max_len=MAX_LEN,
                     chunk=int(os.environ.get("PREFILL_CHUNK", 256 if device == "cuda" else 32)),
                     reuse=os.environ.get("PREFIX_CACHE", "1").lower() not in ("0", "false"),
                     max_waiting=int(os.environ.get("MAX_WAITING", 64)),
                     slots=int(os.environ.get("MAX_RUNNING", 32)),
                     cache_tokens=int(os.environ.get("CACHE_TOKENS", 8 * MAX_LEN)))
print(f"Model loaded on {device}, {'INT8' if use_int8 else 'FP32'} weights.")
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    prompt: Text = Field(min_length=1)
    max_tokens: int = Field(50, ge=1, le=MAX_LEN)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)


@app.exception_handler(RequestValidationError)
async def invalid_request(request, error):
    # the default answer repeats the input, which fails when the input itself can not be written as JSON
    detail = [{key: e[key] for key in ("type", "loc", "msg")} for e in error.errors()]
    return JSONResponse({"detail": detail}, status_code=422)


@app.get("/")
async def root():
    return {"status": "alive"}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def encode(messages):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tok(text, return_tensors="pt").input_ids


async def submit(messages, max_tokens, temperature, top_p):
    ids = await asyncio.to_thread(encode, messages)
    room = MAX_LEN - ids.shape[1]
    if max_tokens is None:
        max_tokens = max(room, 1)
    if max_tokens > room:
        raise HTTPException(status_code=400, detail=f"prompt is {ids.shape[1]} tokens, "
                            f"prompt plus max_tokens must fit in {MAX_LEN}")
    try:
        return engine.submit(ids, max_tokens, temperature, top_p, AsyncQueue())
    except QueueFull as e:
        raise HTTPException(status_code=429, detail=str(e), headers={"Retry-After": "1"})
    except EngineStopped as e:
        raise HTTPException(status_code=503, detail=str(e))


async def submit_prompt(req):
    return await submit([{"role": "user", "content": req.prompt}], req.max_tokens, req.temperature, req.top_p)


@asynccontextmanager
async def closing(reply, receive):
    """Stops the reply when the client disconnects or the response ends."""
    async def watch():
        while (await receive())["type"] != "http.disconnect":
            pass
        reply.close()
    watcher = asyncio.create_task(watch())
    try:
        yield
    finally:
        watcher.cancel()
        reply.close()


class ReplyStream(StreamingResponse):
    def __init__(self, reply, pieces, media_type):
        super().__init__(pieces, media_type=media_type)
        self.reply = reply

    async def __call__(self, scope, receive, send):
        async with closing(self.reply, receive):
            await super().__call__(scope, receive, send)


async def text_pieces(reply):
    stream = TextStream(tok)
    async for token in reply:
        if text := stream.push(token):
            yield text
    if text := stream.new_text():
        yield text


async def whole_text(reply, request):
    async with closing(reply, request.receive):
        return "".join([text async for text in text_pieces(reply)])


@app.post("/generate")
async def generate(req: GenerateRequest, request: Request):
    return {"text": await whole_text(await submit_prompt(req), request)}


@app.post("/generate/stream")
async def generate_stream(req: GenerateRequest):
    reply = await submit_prompt(req)
    return ReplyStream(reply, text_pieces(reply), "text/plain; charset=utf-8")


@app.get("/v1/models")
async def models():
    return model_list()


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, request: Request):
    reply = await submit([m.model_dump() for m in req.messages], req.limit(), req.temperature, req.top_p)
    if req.stream:
        return ReplyStream(reply, chat_chunks(reply, text_pieces(reply), req.wants_usage()), "text/event-stream")
    text = await whole_text(reply, request)
    return chat_response(reply, text)


app.mount("/ui", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "frontend"), html=True))
