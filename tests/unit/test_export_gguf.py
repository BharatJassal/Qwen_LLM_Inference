import json
import numpy as np
import pytest
from gguf import GGUFReader
from safetensors.torch import save_file
from benchmark.export_gguf import GGUFExport


class TestGGUFExport:
    @pytest.fixture
    def state(self, tiny_hf):
        return {k: v.detach().clone() for k, v in tiny_hf.state_dict().items() if k != "lm_head.weight"}

    @pytest.fixture
    def exported(self, tmp_path, tiny_cfg, state):
        fields = ("vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
                  "intermediate_size", "rms_norm_eps", "rope_theta")
        config = {name: getattr(tiny_cfg, name) for name in fields}
        tokenizer = {"model": {"vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
                     "added_tokens": [{"id": 257, "content": "<|im_end|>", "special": True}]}
        (tmp_path / "config.json").write_text(json.dumps({**config, "eos_token_id": 257}))
        (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
        save_file(state, str(tmp_path / "model.safetensors"))
        GGUFExport(tmp_path).write(tmp_path / "out.gguf")
        return GGUFReader(tmp_path / "out.gguf")

    def test_every_weight_is_written_unchanged(self, exported, state):
        written = {t.name: t for t in exported.tensors}
        assert len(written) == len(state)
        for name, w in state.items():
            expected = w.half() if w.dim() == 2 else w
            assert np.array_equal(written[GGUFExport.tensor_name(name)].data, expected.numpy()), name

    def test_output_layer_name(self):
        assert GGUFExport.tensor_name("lm_head.weight") == "output.weight"

    def test_settings_that_change_the_output(self, exported, tiny_cfg):
        assert exported.get_field("qwen2.rope.freq_base").contents() == tiny_cfg.rope_theta
        assert exported.get_field("qwen2.attention.head_count_kv").contents() == tiny_cfg.num_key_value_heads
        assert exported.get_field("tokenizer.ggml.add_bos_token").contents() is False

    def test_tokens(self, exported, tiny_cfg):
        tokens = exported.get_field("tokenizer.ggml.tokens").contents()
        assert len(tokens) == tiny_cfg.vocab_size
        assert tokens[:4] == ["a", "b", "ab", "[PAD3]"] and tokens[257] == "<|im_end|>"
        assert exported.get_field("tokenizer.ggml.merges").contents() == ["a b"]
