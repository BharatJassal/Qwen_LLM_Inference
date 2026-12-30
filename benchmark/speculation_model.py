"""Predicts how much a decode step slows down when it checks guessed tokens, and which replies that makes slower.

cost(width) = cost(1) + extra matmul time + extra attention time

cost(1) is measured, not predicted. Launches and weight reads are paid once per step, so making them cheaper shrinks cost(1) but
not the extras, and speculation then needs more accepted tokens to pay off.

    python -m benchmark.speculation_model                      break-even per setup, from published timings
    python -m benchmark.speculation_model --record FILE        greedy replies of the real model, any machine
    python -m benchmark.speculation_model --replies FILE       predicted speedup for each of those replies
"""
import argparse
import json
from src.speculative import PromptLookup

WIDTHS = (1, 2, 4, 8)
LAYERS, COLS, VOCAB, GATE_UP_ROWS = 24, 896, 151936, 9728
# the size of error that would sink the model, so a predicted gain or loss smaller than this is not a call
MARGIN = 0.15


class StepCost:
    """Milliseconds per decode step at each width.

    Without a CUDA graph the GPU waits idle for launches, and extra work inside the layers hides in that wait.
    The output layer runs last, so its extra time always shows.
    """

    def __init__(self, one, layer_extra, output_extra, attention_extra, idle=0.0):
        self.one = one
        self.layer_extra = layer_extra  # {width: ms}, all matmuls inside the layers
        self.output_extra = output_extra  # {width: ms}
        self.attention_extra = attention_extra  # {width: ms}
        self.idle = idle

    def __call__(self, width):
        inside = self.layer_extra[width] + self.attention_extra[width]
        return self.one + self.output_extra[width] + max(0.0, inside - self.idle)

    def break_even(self, width):
        """Tokens a step of this width must yield to match plain decoding."""
        return self(width) / self(1)


def replay(prompt, reply, stopped, widths, limit, ngram=4):
    """Widths of the steps SpeculativeDecoder takes to write this reply. Needs the tokens only, not the model.

    stopped says the model ended the reply itself, before limit tokens. The EOS token is not part of the reply.
    """
    lookup = PromptLookup(prompt, ngram)
    narrow = level = min(1, len(widths) - 1)
    done, steps = 0, []
    while done < len(reply):
        lookup.add(reply[done])
        done += 1
        if done == limit:
            break
        guess = lookup.guess(min(widths[level] - 1, limit - done - 1))
        steps.append(next(w for w in widths if w > len(guess)))
        hits = 0
        while hits < len(guess) and done < len(reply) and guess[hits] == reply[done]:
            lookup.add(reply[done])
            done += 1
            hits += 1
        if guess and hits == len(guess):
            level = min(level + 1, len(widths) - 1)
        elif guess and hits == 0:
            level = max(level - 1, narrow)
    assert stopped or len(reply) == limit, "a reply that did not stop must reach the limit"
    return steps


def speedup(cost, steps, plain_steps):
    """Predicted speed next to one token per step. The prompt pass is the same in both and left out."""
    return plain_steps * cost(1) / sum(cost(w) for w in steps)


def verdict(ratio):
    if ratio > 1 + MARGIN:
        return "faster"
    if ratio < 1 / (1 + MARGIN):
        return "slower"
    return "too close"


class Published:
    """GTX 1080 Ti timings from benchmark/RESULTS.md."""

    # us per call at 1 and 8 vectors, "Kernel fusion" section. o is from "Perplexity remeasured".
    ENDS = {"INT8": {"gate_up": (28.71, 112.96), "down": (15.91, 51.98), "qkv": (9.31, 20.53), "o": (11.16, 13.45)},
            "FP32": {"gate_up": (97.57, 156.30), "down": (52.55, 103.99), "qkv": (15.80, 24.97), "o": (13.28, 22.81)}}
    # us at 1, 2, 4, 8 vectors before projections were merged, only used for the shape between 1 and 8
    CURVES = {"INT8": {"gate_up": (18.14, 22.99, 39.51, 70.11), "down": (18.27, 24.24, 35.00, 62.24),
                       "qkv": (11.16, 10.65, 10.96, 13.45), "o": (11.16, 10.65, 10.96, 13.45)},
              "FP32": {"gate_up": (55.94, 57.75, 57.10, 79.63), "down": (53.80, 55.38, 56.81, 101.59),
                       "qkv": (13.28, 13.44, 14.20, 22.81), "o": (13.28, 13.44, 14.20, 22.81)}}
    # FP32 graph step in ms for (slots, cache length), "Continuous batching" section
    GRAPH_STEP = {(1, 2048): 11.23, (8, 2048): 16.80, (1, 256): 9.59, (8, 256): 14.00}
    # ms the GPU works per step without a graph, taken from the same kernels launched by one
    BUSY = {"FP32": 9.431, "INT8 + fusion, no graph": 3.360}

    # name: weights, ms per step, whether a CUDA graph launches the kernels
    SETUPS = {"FP32": ("FP32", 1000 / 53.8, False),
              "FP32 + graph": ("FP32", 9.431, True),
              "INT8 + graph": ("INT8", 5.177, True),
              "INT8 + graph + fusion": ("INT8", 3.360, True),
              "FP32 + graph + fusion": ("FP32", 7.607, True),
              "INT8 + fusion, no graph": ("INT8", 1000 / 80.0, False)}

    @classmethod
    def extra_us(cls, weights, name, width):
        """Extra time of one matmul at this width, over one vector."""
        curve = cls.CURVES[weights][name]
        # a wider call can not be cheaper, so where the timings say so it is noise and the lower one counts for both
        part = (min(curve[WIDTHS.index(width):]) - curve[0]) / (curve[-1] - curve[0])
        one, eight = cls.ENDS[weights][name]
        return max(part, 0.0) * (eight - one)

    @classmethod
    def output_extra(cls, weights, width):
        # never measured above one vector, so scaled up by rows from gate_up, which has the same columns
        return cls.extra_us(weights, "gate_up", width) * VOCAB / GATE_UP_ROWS / 1000

    @classmethod
    def layer_extra(cls, weights, width):
        return LAYERS * sum(cls.extra_us(weights, name, width) for name in cls.ENDS[weights]) / 1000

    @classmethod
    def attention_per_cell(cls):
        """ms per extra token and cached position, from how the cache length changes the cost of 7 more slots."""
        g = cls.GRAPH_STEP
        return ((g[8, 2048] - g[1, 2048]) - (g[8, 256] - g[1, 256])) / (7 * (2048 - 256))

    @classmethod
    def extras(cls, weights, cached):
        return ({w: cls.layer_extra(weights, w) for w in WIDTHS}, {w: cls.output_extra(weights, w) for w in WIDTHS},
                {w: cls.attention_per_cell() * cached * (w - 1) for w in WIDTHS})

    @classmethod
    def cost(cls, setup, cached=512):
        weights, one, graph = cls.SETUPS[setup]
        return StepCost(one, *cls.extras(weights, cached), idle=0.0 if graph else one - cls.BUSY[setup])

    @classmethod
    def held_out(cls):
        """(one slot, predicted, measured) ms for FP32, 8 slots, 256 positions. The matmul part comes from other
        benchmarks, but the attention part uses the same four timings."""
        g = cls.GRAPH_STEP
        return g[1, 256], StepCost(g[1, 256], *cls.extras("FP32", 256))(8), g[8, 256]


def record(path, new_tokens):
    import torch
    from benchmark.bench_speculative import PROMPTS, SpeculativeBench
    from src.config import ModelConfig
    from src.generate import greedy_cached
    from src.loader import load_weights
    from src.quantize import quantize_model
    from transformers import AutoTokenizer

    cfg = ModelConfig.from_json("model/config.json")
    bench = SpeculativeBench(AutoTokenizer.from_pretrained("model"), cfg, "cpu", new_tokens, 1)
    fp32 = load_weights("model/model.safetensors")
    replies = []
    for name, weights in (("FP32", fp32), ("INT8", quantize_model(fp32))):
        for task, text in PROMPTS.items():
            ids = bench.encode(text)
            reply = greedy_cached(ids, weights, cfg, new_tokens)[0, ids.shape[1]:].tolist()
            replies.append({"task": task, "weights": name, "prompt": ids[0].tolist(), "reply": reply,
                            "stopped": len(reply) < new_tokens})
            print(f"{name} {task}: {len(reply)} tokens", flush=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"new_tokens": new_tokens, "replies": replies}, f)


def print_break_even():
    one, predicted, measured = Published.held_out()
    print(f"Check against an older graph step (FP32, 1 to 8 slots, 256 positions): from {one:.2f} ms, predicted "
          f"{predicted:.2f}, measured {measured:.2f}. The extra time is {100 * ((predicted - one) / (measured - one) - 1):+.0f}% "
          f"off, the whole step {100 * (predicted / measured - 1):+.0f}%\n")
    print("Predicted, not measured. Tokens a step must yield to match plain decoding, 512 cached positions:\n")
    print("| Setup | ms per step | Width 2 | Width 4 | Width 8 |\n|---|---|---|---|---|")
    for setup in Published.SETUPS:
        cost = Published.cost(setup)
        print(f"| {setup} | {cost(1):.2f} | " + " | ".join(f"{cost.break_even(w):.2f}" for w in WIDTHS[1:]) + " |")


def print_replies(path, widths):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    print(f"Predicted, not measured. Speculation with widths {widths} next to one token per step:\n")
    print("| Setup | Prompt | Tokens per step | Speedup | Call |\n|---|---|---|---|---|")
    for setup, (weights, _, _) in Published.SETUPS.items():
        for r in data["replies"]:
            plain = len(r["reply"]) - 1 + r["stopped"]
            if r["weights"] != weights or plain < 1:
                continue
            steps = replay(r["prompt"], r["reply"], r["stopped"], widths, data["new_tokens"])
            ratio = speedup(Published.cost(setup, len(r["prompt"]) + len(r["reply"]) // 2), steps, plain)
            print(f"| {setup} | {r['task']} | {plain / len(steps):.2f} | {ratio:.2f}x | {verdict(ratio)} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", metavar="FILE")
    parser.add_argument("--replies", metavar="FILE")
    parser.add_argument("--new-tokens", type=int, default=300)
    parser.add_argument("--widths", type=int, nargs="+", default=[1, 4, 8], choices=WIDTHS)
    args = parser.parse_args()
    if args.record:
        record(args.record, args.new_tokens)
    elif args.replies:
        print_replies(args.replies, tuple(args.widths))
    else:
        print_break_even()


if __name__ == "__main__":
    main()
