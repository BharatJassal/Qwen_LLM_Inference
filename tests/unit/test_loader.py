import json
import pytest
import torch
from safetensors.torch import save_file
from src.loader import load_weights
from src.quantize import quantize_model

LAYER = "model.layers.0."


class TestLoadWeights:
    @pytest.fixture
    def raw(self):
        weights = {"model.norm.weight": torch.randn(4), "model.embed_tokens.weight": torch.randn(10, 4)}
        for name, rows in (("q", 8), ("k", 2), ("v", 2)):
            weights[f"{LAYER}self_attn.{name}_proj.weight"] = torch.randn(rows, 4)
            weights[f"{LAYER}self_attn.{name}_proj.bias"] = torch.randn(rows)
        for name in ("gate", "up"):
            weights[f"{LAYER}mlp.{name}_proj.weight"] = torch.randn(6, 4)
        return {key: w.half() for key, w in weights.items()}

    @pytest.fixture
    def loaded(self, raw, tmp_path):
        path = str(tmp_path / "model.safetensors")
        save_file(raw, path)
        return load_weights(path)

    @pytest.mark.parametrize("merged, parts", [
        ("self_attn.qkv_proj.weight", ["self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"]),
        ("self_attn.qkv_proj.bias", ["self_attn.q_proj.bias", "self_attn.k_proj.bias", "self_attn.v_proj.bias"]),
        ("mlp.gate_up_proj.weight", ["mlp.gate_proj.weight", "mlp.up_proj.weight"]),
    ])
    def test_projections_are_merged_in_order(self, raw, loaded, merged, parts):
        assert torch.equal(loaded[LAYER + merged], torch.cat([raw[LAYER + p] for p in parts]).float())
        assert not any(LAYER + p in loaded for p in parts)

    def test_everything_is_fp32(self, loaded):
        assert all(w.dtype == torch.float32 for w in loaded.values())

    def test_split_files_load_like_one(self, raw, loaded, tmp_path):
        folder = tmp_path / "split"
        folder.mkdir()
        # q, k and v end up in different files, like at the edge of a real shard
        files = {key: f"model-{i % 3 + 1:05}-of-00003.safetensors" for i, key in enumerate(raw)}
        for file in set(files.values()):
            save_file({key: raw[key] for key in raw if files[key] == file}, str(folder / file))
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))
        split = load_weights(str(folder))
        assert split.keys() == loaded.keys()
        assert all(torch.equal(split[key], loaded[key]) for key in loaded)

    def test_folder_with_one_file(self, loaded, tmp_path):
        assert load_weights(str(tmp_path)).keys() == loaded.keys()

    def test_loading_as_int8_matches_quantizing_afterwards(self, loaded, tmp_path):
        direct, after = load_weights(str(tmp_path), quantize=True), quantize_model(loaded)
        assert direct.keys() == after.keys()
        for key, value in after.items():
            assert type(direct[key]) is type(value), key
            pairs = zip(direct[key], value) if isinstance(value, tuple) else [(direct[key], value)]
            assert all(torch.equal(a, b) for a, b in pairs), key
