import time
import torch
from torch.profiler import profile, ProfilerActivity
from torch.autograd import DeviceType
from transformers import AutoTokenizer
from src.loader import load_weights
from src.config import MODEL_DIR, ModelConfig
from src.generate import greedy_cached

N = 20
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
cfg = ModelConfig.from_json(f"{MODEL_DIR}/config.json")
weights = load_weights(MODEL_DIR, "cuda")

msgs = [{"role": "user", "content": "Write a story about the ocean."}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt").input_ids.to("cuda")

greedy_cached(ids, weights, cfg, max_new_tokens=5)
torch.cuda.synchronize()
start = time.time()
greedy_cached(ids, weights, cfg, max_new_tokens=N)
torch.cuda.synchronize()
real_ms = (time.time() - start) * 1000

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    out = greedy_cached(ids, weights, cfg, max_new_tokens=N)
    torch.cuda.synchronize()

gpu_events = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
gpu_ms = sum(e.device_time_total for e in gpu_events) / 1000
n = out.shape[1] - ids.shape[1]

print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=12))
print(f"GPU operations per token: {len(gpu_events) / n:.0f}")
print(f"GPU busy time per token:  {gpu_ms / n:.2f} ms")
print(f"Real time per token:      {real_ms / n:.2f} ms (without the profiler)")
prof.export_chrome_trace("trace.json")