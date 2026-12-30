import json
from pathlib import Path
import gguf
import torch
from safetensors import safe_open
from src.loader import weight_files

LAYER_NAMES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
}


class GGUFExport:
    """Writes the weights this engine loads as a llama.cpp file, so both engines start from the same model."""

    def __init__(self, model_dir):
        self.dir = Path(model_dir)
        self.config = json.loads((self.dir / "config.json").read_text(encoding="utf-8"))
        self.tokenizer = json.loads((self.dir / "tokenizer.json").read_text(encoding="utf-8"))

    @staticmethod
    def tensor_name(name):
        if name == "model.embed_tokens.weight":
            return "token_embd.weight"
        if name == "lm_head.weight":
            return "output.weight"
        if name == "model.norm.weight":
            return "output_norm.weight"
        _, _, layer, rest = name.split(".", 3)
        module, kind = rest.rsplit(".", 1)
        return f"blk.{layer}.{LAYER_NAMES[module]}.{kind}"

    def add_config(self, out):
        c = self.config
        out.add_context_length(c.get("max_position_embeddings", 32768))
        out.add_embedding_length(c["hidden_size"])
        out.add_block_count(c["num_hidden_layers"])
        out.add_feed_forward_length(c["intermediate_size"])
        out.add_head_count(c["num_attention_heads"])
        out.add_head_count_kv(c["num_key_value_heads"])
        out.add_layer_norm_rms_eps(c["rms_norm_eps"])
        out.add_rope_freq_base(c["rope_theta"])
        out.add_file_type(gguf.LlamaFileType.MOSTLY_F16)

    def add_tokenizer(self, out):
        size = self.config["vocab_size"]
        tokens = [f"[PAD{i}]" for i in range(size)]
        types = [gguf.TokenType.UNUSED] * size
        for token, i in self.tokenizer["model"]["vocab"].items():
            tokens[i], types[i] = token, gguf.TokenType.NORMAL
        for token in self.tokenizer["added_tokens"]:
            kind = gguf.TokenType.CONTROL if token["special"] else gguf.TokenType.USER_DEFINED
            tokens[token["id"]], types[token["id"]] = token["content"], kind
        merges = [m if isinstance(m, str) else " ".join(m) for m in self.tokenizer["model"]["merges"]]
        out.add_tokenizer_model("gpt2")
        out.add_tokenizer_pre("qwen2")
        out.add_token_list(tokens)
        out.add_token_types(types)
        out.add_token_merges(merges)
        out.add_eos_token_id(self.config["eos_token_id"])
        out.add_add_bos_token(False)

    def write(self, path):
        out = gguf.GGUFWriter(str(path), "qwen2")
        self.add_config(out)
        self.add_tokenizer(out)
        for file in weight_files(self.dir):
            with safe_open(str(file), framework="pt") as f:
                for name in f.keys():
                    w = f.get_tensor(name)
                    w = w.to(torch.float16 if w.dim() == 2 else torch.float32)
                    out.add_tensor(self.tensor_name(name), w.numpy())
        out.write_header_to_file()
        out.write_kv_data_to_file()
        out.write_tensors_to_file()
        out.close()
