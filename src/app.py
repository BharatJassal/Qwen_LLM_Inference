from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
import os
from pydantic import BaseModel, Field
import torch
from transformers import AutoTokenizer
from src.loader import load_weights
from src.config import ModelConfig
from src.generate import stream_sample
from src.batching import BatchEngine
from src.quantize import quantize_model
from src.detokenize import stream_text
from src import kernels
import asyncio
import threading
from fastapi.middleware.cors import CORSMiddleware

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
engine = BatchEngine(weights, cfg, max_len=MAX_LEN) if device == "cuda" else None
cpu_lock = threading.Lock()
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

def cpu_stream(ids, req):
    with cpu_lock:
        yield from stream_sample(ids, weights, cfg, req.max_tokens, req.temperature, req.top_p)

def token_ids(req):
    messages = [{"role": "user", "content": req.prompt}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.to(device)
    if ids.shape[1] + req.max_tokens > MAX_LEN:
        raise HTTPException(status_code=400, detail=f"prompt is {ids.shape[1]} tokens, "
                            f"prompt plus max_tokens must fit in {MAX_LEN}")
    if engine is None:
        return cpu_stream(ids, req)
    try:
        return engine.submit(ids, req.max_tokens, req.temperature, req.top_p)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

def text_pieces(stream):
    try:
        yield from stream_text(tok, stream)
    finally:
        stream.close()

@app.post("/generate")
async def generate(req: GenerateRequest):
    stream = token_ids(req)
    out = await asyncio.to_thread(list, stream)
    return {"text": tok.decode(out, skip_special_tokens=True)}

@app.post("/generate/stream")
def generate_stream(req: GenerateRequest):
    return StreamingResponse(text_pieces(token_ids(req)), media_type="text/plain; charset=utf-8")


app.mount("/ui", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "frontend"), html=True))
