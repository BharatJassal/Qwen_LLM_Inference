import json
import pytest
from src.config import ModelConfig


class TestModelConfig:
    FIELDS = {"vocab_size": 100, "hidden_size": 32, "num_hidden_layers": 3, "num_attention_heads": 4,
              "num_key_value_heads": 2, "intermediate_size": 64, "rms_norm_eps": 1e-4, "rope_theta": 5e5,
              "tie_word_embeddings": True, "eos_token_id": 7}

    def load(self, folder, fields=FIELDS, generation=None):
        (folder / "config.json").write_text(json.dumps(fields))
        if generation is not None:
            (folder / "generation_config.json").write_text(json.dumps(generation))
        return ModelConfig.from_json(str(folder / "config.json"))

    def test_every_field_comes_from_the_file(self, tmp_path):
        cfg = self.load(tmp_path)
        for name in self.FIELDS.keys() - {"eos_token_id"}:
            assert getattr(cfg, name) == self.FIELDS[name], name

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

    @pytest.mark.parametrize("tied, name", [(True, "model.embed_tokens.weight"), (False, "lm_head.weight")])
    def test_output_layer(self, tmp_path, tied, name):
        assert self.load(tmp_path, fields={**self.FIELDS, "tie_word_embeddings": tied}).output_layer == name
