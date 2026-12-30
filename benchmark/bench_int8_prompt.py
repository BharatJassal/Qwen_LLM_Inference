"""INT8 prompt processing: where the INT8 matrix kernel stops beating expanding the weights to FP32.

python -m benchmark.bench_int8_prompt
"""
import statistics
import torch
import torch.nn.functional as F
from src import kernels, layers
from src.config import ModelConfig
from src.loader import load_weights
from src.model import forward
from src.quantize import get_weight, quantize_model

LENGTHS = [9, 16, 24, 32, 48, 64, 96, 128, 256, 512]
PROJECTIONS = ["mlp.gate_up_proj", "mlp.down_proj", "self_attn.qkv_proj", "self_attn.o_proj"]


def expand_two_passes(weights, key):
    """How weights were expanded before: convert to FP32, then scale into a second FP32 matrix."""
    value = weights[key]
    return value[0].to(torch.float32) * value[1] if isinstance(value, tuple) else value


def gemv_in_eights(w, scales, x):
    return torch.cat([kernels.int8_gemv(w, scales, part) for part in x.split(kernels.MAX_BATCH)])


def time_us(fn, reps, trials=5):
    for _ in range(3):
        fn()
    times = []
    for _ in range(trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(reps):
            fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1000 / reps)
    return statistics.median(times)


def row(cells, widths):
    print(" | ".join(f"{c:>{w}}" for c, w in zip(cells, widths)))


def projections(fp32, int8):
    names = ["projection", "rows", "int8 gemm", "gemv in 8s", "expand", "expand (old)", "fp32 cuBLAS"]
    widths = [len(n) + 3 for n in names]
    print("One projection, us per call")
    row(names, widths)
    for name in PROJECTIONS:
        key = f"model.layers.0.{name}.weight"
        w, scales = int8[key]
        for n in LENGTHS:
            x = torch.randn(n, w.shape[1], device="cuda")
            runs = [lambda: kernels.int8_gemm(w, scales, x),
                    lambda: gemv_in_eights(w, scales, x),
                    lambda: F.linear(x, get_weight(int8, key)),
                    lambda: F.linear(x, expand_two_passes(int8, key)),
                    lambda: F.linear(x, fp32[key])]
            row([name.split(".")[1], n] + [f"{time_us(run, 50):.1f}" for run in runs], widths)


def prompts(fp32, int8, cfg):
    """Whole prompt passes. Returns how long a prompt can get before expanding the weights is faster."""
    names = ["tokens", "int8 gemm", "expand", "expand (old)", "fp32", "gemm MB", "expand MB", "old MB"]
    widths = [len(n) + 3 for n in names]
    print("\nWhole prompt, ms (median of 5), and the most GPU memory used on top of the weights")
    row(names, widths)
    generator = torch.Generator().manual_seed(0)
    limit, winning = kernels.MAX_BATCH, True
    for n in LENGTHS:
        ids = torch.randint(0, cfg.vocab_size, (1, n), generator=generator).cuda()

        def run(weights, max_gemm, expand=get_weight):
            before = kernels.MAX_GEMM_BATCH, layers.get_weight
            kernels.MAX_GEMM_BATCH, layers.get_weight = max_gemm, expand
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                ms = time_us(lambda: forward(ids, weights, cfg, last_only=True), 5) / 1000
                return ms, (torch.cuda.max_memory_allocated() - base) / 2 ** 20
            finally:
                kernels.MAX_GEMM_BATCH, layers.get_weight = before

        gemm, gemm_mb = run(int8, n)
        expand, expand_mb = run(int8, kernels.MAX_BATCH)
        old, old_mb = run(int8, kernels.MAX_BATCH, expand_two_passes)
        plain, _ = run(fp32, kernels.MAX_BATCH)
        row([n] + [f"{v:.2f}" for v in (gemm, expand, old, plain)] + [f"{v:.0f}" for v in (gemm_mb, expand_mb, old_mb)],
            widths)
        winning = winning and gemm < expand
        if winning:
            limit = n
    return limit


@torch.no_grad()
def main():
    assert kernels.available(), "the CUDA kernels failed to build"
    print(torch.cuda.get_device_name(), torch.__version__)
    fp32 = load_weights("model/model.safetensors", "cuda")
    int8 = quantize_model(fp32)
    projections(fp32, int8)
    limit = prompts(fp32, int8, ModelConfig.from_json("model/config.json"))
    print(f"\nMAX_GEMM_BATCH in src/kernels.py is {kernels.MAX_GEMM_BATCH}. "
          f"On this GPU the INT8 kernel won for every length up to {limit}.")


if __name__ == "__main__":
    main()
