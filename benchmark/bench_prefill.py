import argparse
import inspect
import threading
import time
import torch
from transformers import AutoTokenizer
from benchmark.bench_app import percentile
from src import kernels
from src.batching import BatchEngine
from src.config import ModelConfig
from src.loader import load_weights
from src.quantize import quantize_model

MAX_LEN = 2048
SHORT = "What is the difference between a process and a thread?"
AFTER, BEFORE = "#2a78d6", "#8a8983"


class PrefillBench:
    def __init__(self, tok, weights, cfg, prompt_len):
        self.tok = tok
        self.weights = weights
        self.cfg = cfg
        source = tok(inspect.getsource(argparse), return_tensors="pt").input_ids
        self.documents = source[0, :source.shape[1] // prompt_len * prompt_len].view(-1, prompt_len)

    def engine(self, chunk, reuse=False):
        engine = BatchEngine(self.weights, self.cfg, max_len=MAX_LEN, chunk=chunk, reuse=reuse)
        for doc in self.documents[:2]:
            list(engine.submit(doc[None], 5, 0.0, 1.0))
        return engine

    def first_token(self, engine, ids):
        start = time.perf_counter()
        req = engine.submit(ids, 5, 0.0, 1.0)
        next(req)
        wait = time.perf_counter() - start
        list(req)
        return wait

    def token_gaps(self, chunk, chats=4, long_prompts=20):
        """Gaps between tokens in running chats while long prompts keep arriving."""
        engine = self.engine(chunk)
        ids = self.tok(SHORT, return_tensors="pt").input_ids
        gaps, waits, done = [], [], threading.Event()

        def chat():
            while not done.is_set():
                req = engine.submit(ids, 500, 0.8, 1.0)
                last = None
                for _ in req:
                    now = time.perf_counter()
                    if last is not None:
                        gaps.append(now - last)
                    last = now
                    if done.is_set():
                        req.close()
        threads = [threading.Thread(target=chat) for _ in range(chats)]
        for t in threads:
            t.start()
        for i in range(long_prompts):
            waits.append(self.first_token(engine, self.documents[i % len(self.documents)][None]))
        done.set()
        for t in threads:
            t.join()
        return gaps, waits

    def follow_ups(self, chunk, reuse):
        """Time to first token for a second question about a document the engine has just read."""
        engine = self.engine(chunk, reuse)
        question = self.tok(SHORT, return_tensors="pt").input_ids[0]
        waits = []
        for doc in self.documents[2:]:
            list(engine.submit(doc[None], 5, 0.0, 1.0))
            waits.append(self.first_token(engine, torch.cat([doc, question])[None]))
        return waits


def panel(parts, y, title, note, rows):
    x0, width = 210, 420
    scale = width / max(value for _, value, _ in rows)
    parts.append(f'<text x="16" y="{y}" font-size="15" font-weight="bold" fill="#0b0b0b">{title}</text>')
    parts.append(f'<text x="16" y="{y + 18}" fill="#52514e">{note}</text>')
    for i, (name, value, color) in enumerate(rows):
        top = y + 30 + i * 32
        w = max(value * scale, 5)
        parts.append(f'<text x="{x0 - 10}" y="{top + 15}" text-anchor="end" fill="#0b0b0b">{name}</text>')
        parts.append(f'<path d="M{x0},{top} h{w - 4:.1f} a4,4 0 0 1 4,4 v12 a4,4 0 0 1 -4,4 h{4 - w:.1f} z" fill="{color}"/>')
        parts.append(f'<text x="{x0 + w + 8:.1f}" y="{top + 15}" font-weight="bold" fill="#0b0b0b">{value * 1000:.0f} ms</text>')
    bottom = y + 30 + len(rows) * 32
    parts.append(f'<line x1="{x0}" y1="{y + 26}" x2="{x0}" y2="{bottom - 8}" stroke="#52514e"/>')


def chart(gaps, follow_ups, prompt_len, chunk, gpu, out):
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 268" font-family="sans-serif" font-size="13">',
             '<rect width="760" height="268" fill="#fcfcfb"/>']
    panel(parts, 26, "Pause in a running chat when a long prompt arrives",
          f"p99 gap between tokens, 4 chats, {prompt_len} token prompts, {gpu}",
          [("whole prompt at once", gaps[0], BEFORE), (f"chunks of {chunk}", gaps[1], AFTER)])
    panel(parts, 154, "Second question about the same document",
          "median time to first token",
          [("no prefix cache", follow_ups[0], BEFORE), ("prefix cache", follow_ups[1], AFTER)])
    parts.append("</svg>")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=int, nargs="+", default=[MAX_LEN, 512, 256, 128])
    parser.add_argument("--pick", type=int, default=256)
    parser.add_argument("--prompt-len", type=int, default=1500)
    parser.add_argument("--out", default="benchmark/prefill.svg")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = load_weights("model/model.safetensors", device)
    if kernels.available():
        weights = quantize_model(weights)
    bench = PrefillBench(AutoTokenizer.from_pretrained("model"), weights, ModelConfig.from_json("model/config.json"),
                         args.prompt_len)

    print("| Chunk | Gap p50 | Gap p99 | Longest gap | Long prompt, first token |\n|---|---|---|---|---|")
    p99 = {}
    for chunk in dict.fromkeys([MAX_LEN, *args.chunks, args.pick]):
        gaps, waits = bench.token_gaps(chunk)
        p99[chunk] = percentile(gaps, 99)
        cells = (percentile(gaps, 50), p99[chunk], max(gaps), percentile(waits, 50))
        name = "whole prompt" if chunk == MAX_LEN else chunk
        print(f"| {name} | " + " | ".join(f"{c * 1000:.1f} ms" for c in cells) + " |", flush=True)

    follow_ups = [percentile(bench.follow_ups(args.pick, reuse), 50) for reuse in (False, True)]
    print("\nSecond question, first token: {:.1f} ms without the prefix cache, {:.1f} ms with it".format(
        *[w * 1000 for w in follow_ups]))
    gpu = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    chart((p99[MAX_LEN], p99[args.pick]), follow_ups, args.prompt_len, args.pick, gpu, args.out)


if __name__ == "__main__":
    main()
