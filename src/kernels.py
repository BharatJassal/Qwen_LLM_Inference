import os
import warnings
import torch
from torch.utils.cpp_extension import load, _get_build_directory

MAX_BATCH = 8
# Above this many rows, layers.linear expands the weights and uses cuBLAS. An estimate, not measured yet:
# benchmark/bench_int8_prompt.py finds the right value for a GPU.
MAX_GEMM_BATCH = 64
HEAD_DIM = 64
ATTENTION_THREADS = 512
SOURCES = ["bindings.cpp", "int8_gemv_ext.cu", "int8_gemm.cu", "fused_ops.cu", "attention.cu"]
_ext = None
_failed = False

def _load():
    global _ext, _failed
    if _ext is None and not _failed:
        lock = os.path.join(_get_build_directory("qwen_kernels", False), "lock")
        if os.path.exists(lock):
            warnings.warn(f"Waiting for another kernel build. If none is running, an earlier one was killed: delete {lock}")
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cuda")
        try:
            _ext = load(name="qwen_kernels", sources=[os.path.join(here, s) for s in SOURCES], verbose=True)
        except Exception as e:
            _failed = True
            warnings.warn(f"CUDA kernels failed to build, falling back to PyTorch: {e}")
    return _ext

def available():
    return torch.cuda.is_available() and _load() is not None

def int8_gemv(w_int8, scales, x, bias=None):
    return _load().int8_gemv(w_int8, scales.reshape(-1), x, bias)

def int8_gemm(w_int8, scales, x, bias=None):
    return _load().int8_gemm(w_int8, scales.reshape(-1), x, bias)

def int8_matmul(w_int8, scales, x, bias=None):
    run = int8_gemv if x.shape[0] <= MAX_BATCH else int8_gemm
    return run(w_int8, scales, x, bias)

def rmsnorm(x, weight, eps):
    return _load().rmsnorm(x.contiguous(), weight, eps)[0]

def add_rmsnorm(x, residual, weight, eps):
    return tuple(_load().rmsnorm(x.contiguous(), weight, eps, residual.contiguous()))

def rope_(x, cos_table, sin_table, pos, heads, head_dim):
    _load().rope_(x, cos_table, sin_table, pos, heads, head_dim)

def silu_mul(gate_up):
    return _load().silu_mul(gate_up.contiguous())

def attention(qkv, k_cache, v_cache, pos):
    return _load().attention(qkv.contiguous(), k_cache, v_cache, pos, ATTENTION_THREADS)
