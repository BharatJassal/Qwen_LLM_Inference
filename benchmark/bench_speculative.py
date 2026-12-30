import argparse
import statistics
import time
import torch
from transformers import AutoTokenizer
from src import kernels
from src.config import ModelConfig
from src.generate import greedy_cached, greedy_graph
from src.loader import load_weights
from src.quantize import quantize_model
from src.speculative import SpeculativeDecoder

ON, OFF = "#2a78d6", "#8a8983"

CODE = '''def moving_average(values, window):
    result = []
    total = 0.0
    for i, value in enumerate(values):
        total += value
        if i >= window:
            total -= values[i - window]
        count = min(i + 1, window)
        result.append(total / count)
    return result


def normalize(values):
    low = min(values)
    high = max(values)
    if high == low:
        return [0.0 for value in values]
    return [(value - low) / (high - low) for value in values]
'''

NOTES = """A process has its own memory, so one process can not read the data of another by accident.
Threads live inside a process and share its memory, which makes them cheap to start and quick to
pass data between. The price is that two threads can change the same data at the same time. A lock
fixes this by letting one thread in at a time, but holding a lock for too long makes the other
threads wait. Python also has a global interpreter lock, so threads help when a program waits on
files or the network, and processes help when it needs more than one core for real computation."""

PROMPTS = {
    "Edit code": f"Rename the variable value to item in this code. Reply with the full code only.\n\n{CODE}",
    "Fix a text": f"Replace the word lock with mutex in this text. Reply with the full text only.\n\n{NOTES}",
    "Summarize": f"Summarize this text in five bullet points.\n\n{NOTES}",
    "Question": "How does a KV cache speed up decoding?",
    "Writing": "Describe a sunset in detail.",
}


class SpeculativeBench:
    def __init__(self, tok, cfg, device, new_tokens, runs):
        self.tok = tok
        self.cfg = cfg
        self.device = device
        self.new_tokens = new_tokens
        self.runs = runs

    def encode(self, text):
        chat = self.tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                            add_generation_prompt=True)
        return self.tok(chat, return_tensors="pt").input_ids.to(self.device)

    def plain(self, ids, weights, n):
        decode = greedy_graph if self.device == "cuda" else greedy_cached
        return decode(ids, weights, self.cfg, n)[0, ids.shape[1]:].tolist()

    def timed(self, decode):
        start = time.perf_counter()
        tokens = decode()
        return tokens, len(tokens) / (time.perf_counter() - start)

    def compare(self, ids, weights):
        off, on = [], []
        # take turns so a warm or busy machine affects both the same
        for _ in range(self.runs):
            expected, rate = self.timed(lambda: self.plain(ids, weights, self.new_tokens))
            off.append(rate)
            decoder = SpeculativeDecoder(weights, self.cfg)
            tokens, rate = self.timed(lambda: list(decoder.stream(ids, self.new_tokens)))
            on.append(rate)
        return statistics.median(off), statistics.median(on), len(tokens) / max(decoder.steps, 1), tokens == expected

    def run(self, name, weights):
        warm = self.encode("Hi")
        self.plain(warm, weights, 5)
        list(SpeculativeDecoder(weights, self.cfg).stream(warm, 5))
        print(f"\n| {name} | Off (tok/s) | On (tok/s) | Speedup | Tokens per step | Same tokens |\n|---|---|---|---|---|---|")
        rates = {}
        for task, text in PROMPTS.items():
            off, on, per_step, same = self.compare(self.encode(text), weights)
            rates[task] = (off, on)
            print(f"| {task} | {off:.1f} | {on:.1f} | {on / off:.2f}x | {per_step:.2f} | {'yes' if same else 'NO'} |",
                  flush=True)
        return rates


def chart(rates, title, note, out):
    x0, width, top, row = 120, 540, 86, 54
    height = top + row * len(rates) + 6
    scale = width / max(max(pair) for pair in rates.values())
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" font-family="sans-serif" font-size="13">',
             f'<rect width="760" height="{height}" fill="#fcfcfb"/>',
             f'<text x="16" y="26" font-size="15" font-weight="bold" fill="#0b0b0b">{title}</text>',
             f'<text x="16" y="44" fill="#52514e">{note}</text>']
    for x, color, label in ((x0, OFF, "off"), (x0 + 60, ON, "on")):
        parts.append(f'<rect x="{x}" y="58" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(f'<text x="{x + 18}" y="69" fill="#0b0b0b">{label}</text>')
    for i, (task, pair) in enumerate(rates.items()):
        y = top + i * row
        parts.append(f'<text x="{x0 - 10}" y="{y + 24}" text-anchor="end" fill="#0b0b0b">{task}</text>')
        for j, (rate, color) in enumerate(zip(pair, (OFF, ON))):
            w, t = rate * scale, y + j * 20
            parts.append(f'<path d="M{x0},{t} h{w - 4:.1f} a4,4 0 0 1 4,4 v10 a4,4 0 0 1 -4,4 h{4 - w:.1f} z" fill="{color}"/>')
            parts.append(f'<text x="{x0 + w + 8:.1f}" y="{t + 14}" fill="#0b0b0b">{rate:.0f}</text>')
    parts.append(f'<line x1="{x0}" y1="{top - 4}" x2="{x0}" y2="{height - 14}" stroke="#52514e"/>')
    parts.append("</svg>")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-tokens", type=int, default=300)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", default="benchmark/speculative.svg")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    bench = SpeculativeBench(AutoTokenizer.from_pretrained("model"), ModelConfig.from_json("model/config.json"),
                             device, args.new_tokens, args.runs)
    weights = load_weights("model/model.safetensors", device)
    name, rates = "FP32", bench.run("FP32", weights)
    if kernels.available():
        name, rates = "INT8", bench.run("INT8", quantize_model(weights))
    chart(rates, f"Speculative decoding, {name} on {gpu}",
          f"tok/s, one request, up to {args.new_tokens} greedy tokens, median of {args.runs}", args.out)


if __name__ == "__main__":
    main()
