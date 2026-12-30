"""Tests the predictions of speculation_model.py on a GPU, one engine setup at a time.

It fails the idea if a predicted step time is more than 15% off, or if no prompt goes from faster with speculation
in one setup to slower in another.

    python -m benchmark.bench_break_even
"""
import argparse
import contextlib
import statistics
import time
import torch
from transformers import AutoTokenizer
from benchmark.bench_attention import graph_us
from benchmark.bench_speculative import PROMPTS, SpeculativeBench
from benchmark.speculation_model import MARGIN, WIDTHS, StepCost, replay, speedup
from src import kernels, layers
from src.config import ModelConfig
from src.layers import cached_attention, linear, rows_and_mask
from src.loader import load_weights
from src.quantize import quantize_model
from src.speculative import SpeculativeDecoder

FILLED = 300  # cached tokens when a step is timed
NOISE = 0.03  # a measured gain or loss smaller than this counts as neither

# name: weights, CUDA graph, RMSNorm + RoPE + SiLU kernels, attention kernel. Projections are always merged.
SETUPS = {"FP32": ("FP32", False, False, False),
          "FP32 + graph": ("FP32", True, False, False),
          "INT8 + graph": ("INT8", True, False, False),
          "INT8 + graph + fusion": ("INT8", True, True, False),
          "INT8 + graph + fusion + attention": ("INT8", True, True, True)}


@contextlib.contextmanager
def engine_setup(small, attention):
    before = layers.USE_SMALL_KERNELS, layers.USE_ATTENTION_KERNEL
    layers.USE_SMALL_KERNELS, layers.USE_ATTENTION_KERNEL = small, attention
    try:
        yield
    finally:
        layers.USE_SMALL_KERNELS, layers.USE_ATTENTION_KERNEL = before


class Decoder(SpeculativeDecoder):
    """Captures its graphs with the prompt pass, so the timed part is decoding only."""

    def prefill(self, ids, max_new_tokens):
        logits = super().prefill(ids, max_new_tokens)
        for width in self.widths:
            # writes past the prompt, where real tokens go later
            self.check([0] * width, ids.shape[1])
        return logits


class Components:
    """Extra ms of the matmuls and of attention at each width, each timed alone."""

    def __init__(self, cfg, timer=graph_us):
        self.cfg = cfg
        self.timer = timer

    def extra(self, call):
        """call(width) returns the function to time."""
        us = {w: self.timer(call(w)) for w in WIDTHS}
        return {w: (us[w] - us[1]) * 1e-3 for w in WIDTHS}

    def matmul(self, weights, key, bias=None):
        cols = (weights[key][0] if isinstance(weights[key], tuple) else weights[key]).shape[1]
        device = weights["model.norm.weight"].device

        def call(w):
            x = torch.randn(w, 1, cols, device=device)
            return lambda: linear(x, weights, key, bias)
        return self.extra(call)

    def attention(self, device):
        H, KV, D = self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim
        length = FILLED * 2
        k, v = (torch.randn(1, KV, length, D, device=device) for _ in range(2))

        def call(w):
            qkv = torch.randn(w, 1, (H + 2 * KV) * D, device=device)
            pos = torch.arange(FILLED, FILLED + w, device=device)
            plain = None if layers.use_attention_kernel(qkv, D) else rows_and_mask(
                pos, torch.arange(length, device=device), 1)
            return lambda: cached_attention(qkv, k, v, pos, H, plain)
        return self.extra(call)

    def measure(self, weights):
        p, n = "model.layers.0.", self.cfg.num_hidden_layers
        parts = [self.matmul(weights, p + "self_attn.qkv_proj.weight", weights[p + "self_attn.qkv_proj.bias"]),
                 self.matmul(weights, p + "self_attn.o_proj.weight"),
                 self.matmul(weights, p + "mlp.gate_up_proj.weight"),
                 self.matmul(weights, p + "mlp.down_proj.weight")]
        attention = self.attention(weights["model.norm.weight"].device)
        return ({w: n * sum(part[w] for part in parts) for w in WIDTHS},
                self.matmul(weights, "model.embed_tokens.weight"), {w: n * attention[w] for w in WIDTHS})


def step_times(weights, cfg, graph, reps=100):
    """Wall clock ms per step at each width, with the picked tokens copied to the CPU as in real decoding."""
    decoder = Decoder(weights, cfg, widths=WIDTHS)
    decoder.use_graphs = graph
    ids = torch.randint(0, 200, (1, FILLED), device=weights["model.norm.weight"].device)
    decoder.prefill(ids, FILLED)
    times = {}
    for w in WIDTHS:
        runs = []
        for _ in range(reps):
            start = time.perf_counter()
            decoder.check([0] * w, FILLED).argmax(dim=-1).tolist()
            runs.append(time.perf_counter() - start)
        times[w] = 1000 * statistics.median(runs)
    return times


def decode(weights, cfg, graph, ids, new_tokens, widths):
    """Reply and seconds after the first token."""
    decoder = Decoder(weights, cfg, widths=widths)
    decoder.use_graphs = graph
    reply, start = [], None
    for token in decoder.stream(ids, new_tokens):
        start = start or time.perf_counter()
        reply.append(token)
    return reply, time.perf_counter() - start if start else 0.0


def compare(weights, cfg, graph, ids, new_tokens, widths, runs):
    """Reply and measured speedup. Both sides use the same decoder, plain decoding is width 1 only."""
    plain, spec = [], []
    # take turns so a warm or busy machine affects both the same
    for _ in range(runs):
        reply, seconds = decode(weights, cfg, graph, ids, new_tokens, (1,))
        plain.append(seconds)
        other, seconds = decode(weights, cfg, graph, ids, new_tokens, widths)
        spec.append(seconds)
        if other != reply:
            print("WARNING: speculation changed the reply, so this row compares different work", flush=True)
    return reply, statistics.median(plain) / statistics.median(spec)


def flips(measured):
    """Prompts that are faster with speculation in one setup and slower in another."""
    tasks = {task for _, task in measured}
    return sorted(t for t in tasks
                  if any(r > 1 + NOISE for (_, task), r in measured.items() if task == t)
                  and any(r < 1 - NOISE for (_, task), r in measured.items() if task == t))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-tokens", type=int, default=300)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--widths", type=int, nargs="+", default=[1, 4, 8], choices=WIDTHS)
    args = parser.parse_args()
    assert kernels.available(), "needs an NVIDIA GPU and the CUDA kernels"

    cfg = ModelConfig.from_json("model/config.json")
    bench = SpeculativeBench(AutoTokenizer.from_pretrained("model"), cfg, "cuda", args.new_tokens, args.runs)
    fp32 = load_weights("model/model.safetensors", "cuda")
    models = {"FP32": fp32, "INT8": quantize_model(fp32)}
    parts, costs, worst = Components(cfg), {}, 0.0

    with torch.no_grad():
        print(f"{torch.cuda.get_device_name()}\n\n| Setup | Width | Predicted ms | Measured ms | Error | Break-even |\n"
              "|---|---|---|---|---|---|")
        for setup, (name, graph, small, attention) in SETUPS.items():
            with engine_setup(small, attention):
                extras = parts.measure(models[name])
                times = step_times(models[name], cfg, graph)
                # the time the GPU waits for launches is what a graph saves
                idle = 0.0 if graph else max(0.0, times[1] - step_times(models[name], cfg, True)[1])
            costs[setup] = cost = StepCost(times[1], *extras, idle=idle)
            print(f"| {setup} | 1 | | {times[1]:.3f} | | |")
            for w in WIDTHS[1:]:
                error = cost(w) / times[w] - 1
                worst = max(worst, abs(error))
                print(f"| | {w} | {cost(w):.3f} | {times[w]:.3f} | {100 * error:+.1f}% | {times[w] / times[1]:.2f} |",
                      flush=True)

        print("\n| Setup | Prompt | Tokens per step | Predicted | Measured | Same direction |\n|---|---|---|---|---|---|")
        measured = {}
        for setup, (name, graph, small, attention) in SETUPS.items():
            for task, text in PROMPTS.items():
                ids = bench.encode(text)
                with engine_setup(small, attention):
                    reply, ratio = compare(models[name], cfg, graph, ids, args.new_tokens, tuple(args.widths), args.runs)
                stopped = len(reply) < args.new_tokens
                plain = len(reply) - 1 + stopped
                steps = replay(ids[0].tolist(), reply, stopped, tuple(args.widths), args.new_tokens)
                predicted = speedup(costs[setup], steps, plain)
                measured[setup, task] = ratio
                same = "yes" if (predicted > 1) == (ratio > 1) else "NO"
                print(f"| {setup} | {task} | {plain / len(steps):.2f} | {predicted:.2f}x | {ratio:.2f}x | {same} |",
                      flush=True)

    found = flips(measured)
    print(f"\nWorst step time error: {100 * worst:.1f}%, limit {100 * MARGIN:.0f}%: {'FAILS' if worst > MARGIN else 'holds'}")
    print(f"Prompts that flip from faster to slower: {', '.join(found) if found else 'none, FAILS'}")


if __name__ == "__main__":
    main()
