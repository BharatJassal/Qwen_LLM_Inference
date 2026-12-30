import dataclasses
import torch
from src.generate import greedy, greedy_cached, greedy_graph, stream_sample
from src.model import forward
from src.speculative import SpeculativeDecoder


class Prompts:
    FRANCE = "What is the capital of France?"
    SUNSET = "Describe a sunset in detail."
    KV_CACHE = "How does a KV cache speed up decoding?"
    QUANTIZATION = "What does INT8 quantization do to model weights?"
    THREADS = "What is the difference between a process and a thread?"
    UNIT_TESTS = "Write a detailed guide to unit testing in Python with examples."
    ALL = [FRANCE, SUNSET, KV_CACHE, QUANTIZATION, THREADS, UNIT_TESTS]


class Model:
    def __init__(self, weights, cfg):
        self.weights = weights
        self.cfg = cfg

    def with_eos(self, *ids):
        return Model(self.weights, dataclasses.replace(self.cfg, eos_token_ids=ids))

    def logits(self, ids):
        return self.step(ids)[0]

    def step(self, ids, cache=None):
        return forward(ids, self.weights, self.cfg, cache)

    def greedy(self, ids, n):
        return greedy(ids, self.weights, self.cfg, n)

    def cached(self, ids, n):
        return greedy_cached(ids, self.weights, self.cfg, n)

    def graph(self, ids, n):
        return greedy_graph(ids, self.weights, self.cfg, n)

    def stream(self, ids, n, temperature=0.0, top_p=1.0):
        return list(stream_sample(ids, self.weights, self.cfg, n, temperature, top_p))

    def speculative(self, *args, **kwargs):
        return SpeculativeDecoder(self.weights, self.cfg, *args, **kwargs)

    def reply(self, ids, n):
        return self.cached(ids, n)[0, ids.shape[1]:].tolist()


class ByteTokenizer:
    END = 257

    def __call__(self, text, return_tensors=None):
        ids = list(text.encode("utf-8"))
        encoding = type("Encoding", (), {})()
        encoding.input_ids = torch.tensor([ids]) if return_tensors == "pt" else ids
        return encoding

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "".join(m["content"] for m in messages)

    def decode(self, ids, skip_special_tokens=False):
        return bytes(int(i) for i in ids if i < 256).decode("utf-8", errors="replace")


def max_error(a, b):
    return (a - b).abs().max().item()


def relative_error(a, b):
    return max_error(a, b) / b.abs().max().item()
