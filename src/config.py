from dataclasses import dataclass
import json
import os

MODEL_DIR = os.environ.get("MODEL_DIR", "model")

@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    eos_token_ids: tuple

    @classmethod
    def from_json(cls, json_file: str):
        with open(json_file, "r") as f:
            config = json.load(f)
        # <|endoftext|> is only listed in generation_config.json
        eos = as_list(config["eos_token_id"])
        gen_file = os.path.join(os.path.dirname(json_file), "generation_config.json")
        if os.path.exists(gen_file):
            with open(gen_file, "r") as f:
                eos += [t for t in as_list(json.load(f).get("eos_token_id", [])) if t not in eos]
        return cls(
            vocab_size = config["vocab_size"],
            hidden_size = config["hidden_size"],
            num_hidden_layers = config["num_hidden_layers"],
            num_attention_heads = config["num_attention_heads"],
            num_key_value_heads = config["num_key_value_heads"],
            head_dim = config["hidden_size"] // config["num_attention_heads"],
            intermediate_size = config["intermediate_size"],
            rms_norm_eps = config["rms_norm_eps"],
            rope_theta = config["rope_theta"],
            tie_word_embeddings = config["tie_word_embeddings"],
            eos_token_ids = tuple(eos)
        )

    @property
    def output_layer(self):
        # small Qwen models reuse the embedding table, 7B and up have a separate matrix
        return "model.embed_tokens.weight" if self.tie_word_embeddings else "lm_head.weight"


def as_list(x):
    return list(x) if isinstance(x, list) else [x]

if __name__ == "__main__":
    config = ModelConfig.from_json(f"{MODEL_DIR}/config.json")
    print(config)