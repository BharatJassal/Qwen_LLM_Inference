import asyncio
import os
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
import torch
from transformers import AutoTokenizer
from src import kernels
from src.batching import BatchEngine, QueueFull
from src.config import ModelConfig
from src.detokenize import stream_text
from src.loader import load_weights
from src.openai_api import ChatRequest, chat_chunks, chat_response, model_list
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
                     reuse=os.environ.get("PREFIX_CACHE", "1") == "1",
                     max_waiting=int(os.environ.get("MAX_WAITING", 64)))
print(f"Model loaded on {device}, {'INT8' if use_int8 else 'FP32'} weights.")
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(50, ge=1, le=MAX_LEN)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    top_p: float = Field(0.9, gt=0.0, le=1.0)


@app.get("/")
def root():
    return {"status": "alive"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def submit(messages, max_tokens, temperature, top_p):
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids
    room = MAX_LEN - ids.shape[1]
    if max_tokens is None:
        max_tokens = max(room, 1)
    if max_tokens > room:
        raise HTTPException(status_code=400, detail=f"prompt is {ids.shape[1]} tokens, "
                            f"prompt plus max_tokens must fit in {MAX_LEN}")
    try:
        return engine.submit(ids, max_tokens, temperature, top_p)
    except QueueFull as e:
        raise HTTPException(status_code=429, detail=str(e), headers={"Retry-After": "1"})


def submit_prompt(req):
    return submit([{"role": "user", "content": req.prompt}], req.max_tokens, req.temperature, req.top_p)


def text_pieces(reply):
    try:
        yield from stream_text(tok, reply)
    finally:
        reply.close()


@app.post("/generate")
async def generate(req: GenerateRequest):
    out = await asyncio.to_thread(list, submit_prompt(req))
    return {"text": tok.decode(out, skip_special_tokens=True)}


@app.post("/generate/stream")
def generate_stream(req: GenerateRequest):
    return StreamingResponse(text_pieces(submit_prompt(req)), media_type="text/plain; charset=utf-8")


@app.get("/v1/models")
def models():
    return model_list()


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest):
    reply = submit([m.model_dump() for m in req.messages], req.limit(), req.temperature, req.top_p)
    if req.stream:
        return StreamingResponse(chat_chunks(reply, text_pieces(reply)), media_type="text/event-stream")
    out = await asyncio.to_thread(list, reply)
    return chat_response(reply, tok.decode(out, skip_special_tokens=True))


app.mount("/ui", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "frontend"), html=True))
