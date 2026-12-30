import json
import pytest
from src.config import ModelConfig


class TestModelConfig:
    FIELDS = {"vocab_size": 100, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
              "num_key_value_heads": 2, "intermediate_size": 64, "rms_norm_eps": 1e-6, "rope_theta": 1e6,
              "tie_word_embeddings": True, "eos_token_id": 7}

    def load(self, folder, fields=FIELDS, generation=None):
        (folder / "config.json").write_text(json.dumps(fields))
        if generation is not None:
            (folder / "generation_config.json").write_text(json.dumps(generation))
        return ModelConfig.from_json(str(folder / "config.json"))

    def test_head_dim_is_derived(self, tmp_path):
        assert self.load(tmp_path).head_dim == 8

    @pytest.mark.parametrize("generation, expected", [
        (None, (7,)),
        ({}, (7,)),
        ({"eos_token_id": 9}, (7, 9)),
        ({"eos_token_id": [7, 9]}, (7, 9)),
    ])
    def test_eos_ids_are_merged_without_duplicates(self, tmp_path, generation, expected):
        assert self.load(tmp_path, generation=generation).eos_token_ids == expected

    def test_missing_field_is_an_error(self, tmp_path):
        with pytest.raises(KeyError):
            self.load(tmp_path, fields={"vocab_size": 100})
