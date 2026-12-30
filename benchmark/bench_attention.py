import argparse
import statistics
import threading
import time
import torch
from transformers import AutoTokenizer
from benchmark.bench_speculative import chart
from src import kernels, layers
from src.batching import BatchEngine
from src.config import ModelConfig
from src.generate import greedy_graph
from src.layers import cached_attention, rows_and_mask
from src.loader import load_weights
from src.quantize import quantize_model

THREADS = (256, 512, 1024)
LENGTHS = ((300, 512), (1000, 1024), (300, 2048), (2000, 2048))
CALLS = 50


def graph_us(fn, reps=20):
    """GPU time per call, replayed from a CUDA graph so Python launch time does not count."""
    # graph capture needs a warmup run on a side stream first
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(CALLS):
            fn()
    graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / (reps * CALLS)


class LayerBench:
    """One layer of attention for one new token."""

    def __init__(self, cfg):
        self.cfg = cfg

    def times(self, filled, length):
        H, KV, D = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
        qkv = torch.randn(1, 1, (H + 2 * KV) * D, device="cuda")
        k, v = (torch.randn(1, KV, length, D, device="cuda") for _ in range(2))
        pos = torch.tensor([filled], device="cuda")
        plain = rows_and_mask(pos, torch.arange(length, device="cuda"), 1)
        off = graph_us(lambda: cached_attention(qkv, k, v, pos, H, plain))
        on = []
        for kernels.ATTENTION_THREADS in THREADS:
            on.append(graph_us(lambda: cached_attention(qkv, k, v, pos, H)))
        return off, on

    def run(self):
        """Prints the table and returns the thread count that was fastest overall."""
        print("| Filled / cache length | Off (us) | " + " | ".join(f"On, {t} threads (us)" for t in THREADS) + " |")
        print("|---|---|" + "---|" * len(THREADS))
        ratios = [0.0] * len(THREADS)
        for filled, length in LENGTHS:
            off, on = self.times(filled, length)
            ratios = [r + t / off for r, t in zip(ratios, on)]
            print(f"| {filled} / {length} | {off:.2f} | " + " | ".join(f"{t:.2f}" for t in on) + " |", flush=True)
        return THREADS[ratios.index(min(ratios))]


class DecodeBench:
    def __init__(self, ids, cfg, new_tokens, runs):
        self.ids = ids
        self.cfg = cfg
        self.new_tokens = new_tokens
        self.runs = runs

    def alone(self, weights):
        return greedy_graph(self.ids, weights, self.cfg, self.new_tokens)[0, self.ids.shape[1]:].tolist()

    def served(self, engine, requests):
        replies = [None] * requests

        def ask(i):
            replies[i] = list(engine.submit(self.ids, self.new_tokens, 0.0, 1.0))
        threads = [threading.Thread(target=ask, args=(i,)) for i in range(requests)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return sum(replies, [])

    def rate(self, fn):
        fn()
        rates = []
        for _ in range(self.runs):
            start = time.perf_counter()
            tokens = fn()
            rates.append(len(tokens) / (time.perf_counter() - start))
        return statistics.median(rates), tokens

    def measure(self, weights, on):
        layers.USE_ATTENTION_KERNEL = on
        engine = BatchEngine(weights, self.cfg)
        return {"One request": self.rate(lambda: self.alone(weights)),
                "Server, 1 chat": self.rate(lambda: self.served(engine, 1)),
                "Server, 8 chats": self.rate(lambda: self.served(engine, 8))}

    def run(self, name, weights):
        off, on = self.measure(weights, False), self.measure(weights, True)
        print(f"\n| {name} | Off (tok/s) | On (tok/s) | Speedup | Same tokens |\n|---|---|---|---|---|")
        for case in off:
            (a, before), (b, after) = off[case], on[case]
            print(f"| {case} | {a:.1f} | {b:.1f} | {b / a:.2f}x | {'yes' if before == after else 'NO'} |", flush=True)
        return {case: (off[case][0], on[case][0]) for case in off}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-tokens", type=int, default=300)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", default="benchmark/attention.svg")
    args = parser.parse_args()
    assert kernels.available(), "needs an NVIDIA GPU and the CUDA kernels"

    cfg = ModelConfig.from_json("model/config.json")
    tok = AutoTokenizer.from_pretrained("model")
    text = tok.apply_chat_template([{"role": "user", "content": "Describe a sunset in detail."}], tokenize=False,
                                   add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").input_ids.cuda()
    fp32 = load_weights("model/model.safetensors", "cuda")

    with torch.no_grad():
        default = kernels.ATTENTION_THREADS
        best = LayerBench(cfg).run()
        kernels.ATTENTION_THREADS = best
        print(f"\nFastest with {best} threads per block, used below. The default in src/kernels.py is {default}.")
        bench = DecodeBench(ids, cfg, args.new_tokens, args.runs)
        bench.run("FP32", fp32)
        rates = bench.run("INT8", quantize_model(fp32))
    chart(rates, f"Fused attention kernel, INT8 on {torch.cuda.get_device_name()}",
          f"tok/s, {args.new_tokens} greedy tokens per request, median of {args.runs}", args.out)


if __name__ == "__main__":
    main()
