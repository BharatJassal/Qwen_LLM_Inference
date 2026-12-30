import ctypes
import shutil
import subprocess
from pathlib import Path
import pytest
import torch
from src import kernels, layers
from src.quantize import dequantize_weight, quantize_weight
from tests.base import relative_error

HOST = Path(__file__).with_name("int8_gemm_host.cpp")


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("needs a C++ compiler")
    out = tmp_path_factory.mktemp("host") / "int8_gemm.so"
    subprocess.run([compiler, "-std=c++20", "-O1", "-shared", "-fPIC", "-pthread", "-Wno-unknown-pragmas",
                    str(HOST), "-o", str(out)], check=True)
    return ctypes.CDLL(str(out)).int8_gemm_host


class TestKernelSource:
    """The real kernel source, compiled for the CPU. Checks its arithmetic and indexing, not the GPU build or speed."""

    def run(self, host, tile, w, scale, x, bias=None):
        guard = 64
        out = torch.full((len(x) * len(w) + guard,), 12345.0)
        pointer = lambda t: None if t is None else ctypes.c_void_p(t.data_ptr())
        host(tile, pointer(w), pointer(scale), pointer(x), pointer(bias), pointer(out), *w.shape, len(x))
        assert (out[-guard:] == 12345.0).all(), "wrote past the end"
        return out[:-guard].view(len(x), len(w))

    def inputs(self, rows, cols, batch):
        torch.manual_seed(0)
        return *quantize_weight(torch.randn(rows, cols)), torch.randn(batch, cols), torch.randn(rows)

    @pytest.mark.parametrize("tile, batch", [(16, 9), (16, 16), (32, 17), (32, 32), (32, 33), (32, 64)])
    @pytest.mark.parametrize("rows, cols", [(64, 64), (36, 36), (33, 100), (1, 4)])
    def test_matches_pytorch(self, host, tile, batch, rows, cols):
        w, scale, x, bias = self.inputs(rows, cols, batch)
        expected = x @ dequantize_weight(w, scale).T
        assert relative_error(self.run(host, tile, w, scale, x), expected) < 1e-5
        assert relative_error(self.run(host, tile, w, scale, x, bias), expected + bias) < 1e-5

    def test_longest_real_row(self, host):
        w, scale, x, _ = self.inputs(32, 4864, 16)
        assert relative_error(self.run(host, 16, w, scale, x), x @ dequantize_weight(w, scale).T) < 1e-5

    def test_result_does_not_depend_on_the_batch(self, host):
        w, scale, x, _ = self.inputs(40, 64, 40)
        whole = self.run(host, 32, w, scale, x)
        assert torch.equal(whole[:12], self.run(host, 16, w, scale, x[:12]))
        assert torch.equal(whole[7:29], self.run(host, 32, w, scale, x[7:29].clone()))


class TestRouting:
    @pytest.mark.parametrize("shape, used", [
        ((1, 1), "int8_gemv"), ((8, 1), "int8_gemv"), ((1, 9), "int8_gemm"), ((1, 64), "int8_gemm"),
        ((2, 32), "int8_gemm"), ((1, 65), None),
    ])
    def test_kernel_for_each_size(self, monkeypatch, shape, used):
        calls = []

        class Ext:
            def __getattr__(self, name):
                def run(w, scale, x, bias):
                    calls.append(name)
                    return torch.nn.functional.linear(x, dequantize_weight(w, scale[:, None]), bias)
                return run
        monkeypatch.setattr(kernels, "_ext", Ext())
        monkeypatch.setattr(layers, "use_kernels", lambda x: True)
        w, bias = quantize_weight(torch.randn(12, 8)), torch.randn(12)
        x = torch.randn(*shape, 8)
        out = layers.linear(x, {"w": w}, "w", bias)
        assert calls == ([used] if used else [])
        assert torch.allclose(out, torch.nn.functional.linear(x, dequantize_weight(*w), bias), atol=1e-5)
