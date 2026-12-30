import argparse
import math
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from benchmark.export_gguf import GGUFExport
from src.config import ModelConfig
from src.loader import load_weights
from src.model import forward
from src.quantize import memory, quantize_model

MB = 1024 ** 2


class Engine:
    def __init__(self, weights, cfg, window):
        self.weights = weights
        self.cfg = cfg
        self.window = window

    @torch.no_grad()
    def loss(self, ids):
        """Summed loss over the second half of the window, which is the part llama.cpp scores."""
        half = self.window // 2
        logits, _ = forward(ids[None], self.weights, self.cfg)
        return F.cross_entropy(logits[0, half:-1].float(), ids[half + 1:], reduction="sum").item()

    def perplexity(self, ids, windows):
        scored = windows * (self.window - self.window // 2 - 1)
        total = 0.0
        for i in range(windows):
            total += self.loss(ids[i * self.window:(i + 1) * self.window])
            print(f"\r  window {i + 1} of {windows}", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        return math.exp(total / scored)


class LlamaCpp:
    def __init__(self, folder, window, gpu_layers):
        self.window = window
        self.gpu_layers = gpu_layers
        self.scorer, self.quantizer = (self.find(folder, name) for name in ("llama-perplexity", "llama-quantize"))

    @staticmethod
    def find(folder, name):
        exe = shutil.which(name, path=folder)
        if exe is None:
            sys.exit(f"{name} not found. On a Mac: brew install llama.cpp. Otherwise pass its folder with --llama")
        return exe

    def files(self, model_dir):
        full, q8 = (Path(model_dir) / f"{kind}.gguf" for kind in ("fp16", "q8_0"))
        if not full.exists():
            GGUFExport(model_dir).write(full)
        if not q8.exists():
            subprocess.run([self.quantizer, str(full), str(q8), "Q8_0"], check=True, capture_output=True)
        return full, q8

    @staticmethod
    def parse(output):
        match = re.search(r"Final estimate: PPL = ([\d.]+)", output)
        if match is None:
            raise RuntimeError(f"llama.cpp gave no perplexity:\n{output[-2000:]}")
        return float(match.group(1))

    def perplexity(self, gguf, text, windows):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "text.txt"
            path.write_bytes(text.encode("utf-8"))
            run = subprocess.run([self.scorer, "-m", str(gguf), "-f", str(path), "-c", str(self.window), "-b",
                                  str(self.window), "--chunks", str(windows), "-ngl", str(self.gpu_layers)],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace")
        return self.parse(run.stdout + run.stderr)


def wikitext():
    archive = hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset")
    with zipfile.ZipFile(archive) as z:
        name = next(n for n in z.namelist() if n.endswith("wiki.test.raw"))
        return z.read(name).decode("utf-8")


def report(rows):
    print("| Setup | Size | Perplexity | Cost of 8 bit |\n|---|---|---|---|")
    for name, size, ppl, full in rows:
        cost = "" if full is None else f"{100 * (ppl / full - 1):+.2f}%"
        print(f"| {name} | {size / MB:.0f} MB | {ppl:.4f} | {cost} |")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=100)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--llama", help="folder with the llama.cpp programs, found on the PATH by default")
    parser.add_argument("--gpu-layers", type=int, default=99, help="0 keeps llama.cpp on the CPU")
    parser.add_argument("--model", default="model")
    parser.add_argument("--text", help="text file to score, WikiText 2 by default")
    args = parser.parse_args()

    llama = LlamaCpp(args.llama, args.window, args.gpu_layers)
    files = llama.files(args.model)
    text = Path(args.text).read_text(encoding="utf-8") if args.text else wikitext()
    ids = AutoTokenizer.from_pretrained(args.model)(text, return_tensors="pt").input_ids[0]
    windows = min(args.windows, len(ids) // args.window)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = ModelConfig.from_json(f"{args.model}/config.json")
    weights = load_weights(f"{args.model}/model.safetensors", device)
    rows, full = [], None
    for name in ("This engine, FP32", "This engine, INT8"):
        print(name, file=sys.stderr)
        if full:
            weights = quantize_model(weights)
        ppl = Engine(weights, cfg, args.window).perplexity(ids.to(device), windows)
        rows.append((name, memory(weights)[0], ppl, full))
        full = full or ppl
    full = None
    for name, gguf in zip(("llama.cpp, FP16", "llama.cpp, Q8_0"), files):
        print(name, file=sys.stderr)
        ppl = llama.perplexity(gguf, text, windows)
        rows.append((name, Path(gguf).stat().st_size, ppl, full))
        full = full or ppl

    print(f"{windows} windows of {args.window} tokens\n")
    report(rows)
    gap = abs(rows[2][2] / rows[0][2] - 1)
    if gap > 0.005:
        print(f"\nThe two full precision runs differ by {100 * gap:.2f}%. They should agree, so don't trust this table.")


if __name__ == "__main__":
    main()
