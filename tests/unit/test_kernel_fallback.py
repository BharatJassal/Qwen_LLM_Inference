import pytest
from src import kernels, layers


class TestKernelFallback:
    @pytest.fixture(autouse=True)
    def broken_build(self, monkeypatch):
        self.builds = 0

        def load(*args, **kwargs):
            self.builds += 1
            raise RuntimeError("Ninja is required to load C++ extensions")
        monkeypatch.setattr(kernels.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(kernels, "load", load)
        monkeypatch.setattr(kernels, "_ext", None)
        monkeypatch.setattr(kernels, "_failed", False)

    def test_failed_build_warns_instead_of_crashing(self):
        with pytest.warns(UserWarning, match="falling back to PyTorch"):
            assert not kernels.available()

    @pytest.mark.filterwarnings("ignore:CUDA kernels failed")
    def test_failed_build_is_not_retried(self):
        for _ in range(3):
            kernels.available()
        assert self.builds == 1


class TestAttentionKernelSwitch:
    @pytest.fixture(autouse=True)
    def working_kernels(self, monkeypatch):
        monkeypatch.setattr(layers, "use_kernels", lambda x: True)

    def test_only_used_for_its_head_size(self):
        assert layers.use_attention_kernel(None, 64)
        assert not layers.use_attention_kernel(None, 128)

    def test_can_be_switched_off(self, monkeypatch):
        monkeypatch.setattr(layers, "USE_ATTENTION_KERNEL", False)
        assert not layers.use_attention_kernel(None, 64)
