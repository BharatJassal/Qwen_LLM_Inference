import dataclasses
import torch
from transformers import AutoTokenizer
from src.loader import load_weights
from src.config import ModelConfig
from src.generate import greedy_cached, stream_sample

cfg = ModelConfig.from_json("model/config.json")
# <|im_end|> from config.json and <|endoftext|> from generation_config.json
assert cfg.eos_token_ids == (151645, 151643), cfg.eos_token_ids
print("eos ids:", cfg.eos_token_ids)

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("model")
weights = load_weights("model/model.safetensors", device)
ids = tok("The capital of France is", return_tensors="pt").input_ids.to(device)
first = greedy_cached(ids, weights, cfg, max_new_tokens=1)[0, -1].item()

# any id in the list stops generation, not only the first
stop = dataclasses.replace(cfg, eos_token_ids=(151645, first))
assert greedy_cached(ids, weights, stop, max_new_tokens=10).shape[1] == ids.shape[1]
assert list(stream_sample(ids, weights, stop, 10, 0.0, 1.0)) == []
print("EOS Pass.")
