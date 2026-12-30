import ctypes
import shutil
import subprocess
from pathlib import Path
import pytest
import torch
from src import layers
from tests.base import relative_error

SOURCE = Path(__file__).parent.parent / "host" / "attention_host.cpp"
COMPILER = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    if COMPILER is None:
        pytest.skip("needs a C++ compiler")
    lib = tmp_path_factory.mktemp("host") / "attention_host.so"
    subprocess.run([COMPILER, "-std=c++20", "-O2", "-Wno-unknown-pragmas", "-shared", "-fPIC", "-pthread",
                    str(SOURCE), "-o", str(lib)], check=True)
    return ctypes.CDLL(str(lib))


class TestAttentionKernelOnCPU:
    """The real kernel source against PyTorch, with CUDA threads played by CPU threads."""

    LENGTH = 160

    def run(self, host, qkv, k, v, pos, heads, threads, reverse):
        slots, kv, length, dim = k.shape
        out = torch.full((len(pos), 1, heads * dim), float("nan"))
        host.attention_host(*(ctypes.c_void_p(t.data_ptr()) for t in (qkv, k, v, pos, out)), heads, kv,
                            len(pos) // slots, length, dim, len(pos) * heads, threads, int(reverse))
        return out

    # 14 and 2 heads of 64 is Qwen2.5 0.5B, 12 and 2 of 128 is 1.5B, 28 and 4 is 7B
    @pytest.mark.parametrize("heads, kv, dim, starts, tokens, threads", [
        (14, 2, 64, [70], 1, 64),
        (4, 2, 64, [0, 5, 130], 4, 128),
        (12, 2, 128, [0], 1, 128),
        (12, 2, 128, [150], 1, 512),
        (4, 2, 128, [0, 5, 130], 4, 128),
        (4, 2, 128, [3, 64], 8, 256),
        (28, 4, 128, [33], 1, 128),
    ])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_matches_pytorch(self, host, heads, kv, dim, starts, tokens, threads, reverse):
        torch.manual_seed(0)
        qkv = torch.randn(len(starts) * tokens, 1, (heads + 2 * kv) * dim)
        # the unused part of the cache is junk, which must not leak in
        k, v = (torch.full((len(starts), kv, self.LENGTH, dim), 50.0) for _ in range(2))
        for slot, n in enumerate(starts):
            k[slot, :, :n].normal_()
            v[slot, :, :n].normal_()
        pos = torch.tensor([n + i for n in starts for i in range(tokens)])
        k_plain, v_plain = k.clone(), v.clone()
        plain = layers.rows_and_mask(pos, torch.arange(self.LENGTH), len(starts))
        expected = layers.cached_attention(qkv, k_plain, v_plain, pos, heads, plain)

        assert relative_error(self.run(host, qkv, k, v, pos, heads, threads, reverse), expected) < 1e-5
        assert torch.equal(k, k_plain)
        assert torch.equal(v, v_plain)
