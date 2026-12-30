import time, torch
from transformers import AutoTokenizer
from src.loader import load_weights
from src.config import MODEL_DIR, ModelConfig
from src.generate import greedy_cached, greedy_graph
from src.quantize import quantize_model

device = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL_DIR)
cfg = ModelConfig.from_json(f"{MODEL_DIR}/config.json")
fp32 = load_weights(MODEL_DIR, device)
int8 = quantize_model(fp32)

msgs = [{"role": "user", "content": "Write a story about the ocean."}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt").input_ids.to(device)

for name, w in [("fp32", fp32), ("int8", int8)]:
    for decode in (greedy_cached, greedy_graph):
        decode(ids, w, cfg, max_new_tokens=5)
        torch.cuda.synchronize()
        start = time.time()
        out = decode(ids, w, cfg, max_new_tokens=300)
        torch.cuda.synchronize()
        n = out.shape[1] - ids.shape[1]
        print(f"{name} {decode.__name__}: {n / (time.time() - start):.1f} tok/s")
