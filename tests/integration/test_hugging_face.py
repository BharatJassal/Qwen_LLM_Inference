import pytest
import torch
from src.config import MODEL_DIR
from src.layers import embedding, rmsnorm, attention, mlp
from tests.base import Prompts, max_error


class TestAgainstHuggingFace:
    @pytest.fixture(scope="class")
    def ids(self, tok, device):
        return tok(Prompts.FRANCE, return_tensors="pt").input_ids.to(device)

    @pytest.fixture(scope="class")
    def ref(self, ids, device):
        from transformers import AutoModelForCausalLM
        hf = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32).to(device).eval()
        outputs = {}

        def save(name):
            def hook(module, inputs, output):
                outputs[name] = output[0] if isinstance(output, tuple) else output
            return hook
        hf.model.layers[0].self_attn.register_forward_hook(save("attention"))
        hf.model.layers[0].mlp.register_forward_hook(save("mlp"))
        with torch.no_grad():
            outputs["logits"] = hf(ids).logits
        return outputs

    def test_first_layer(self, fp32, ids, ref):
        w, eps = fp32.weights, fp32.cfg.rms_norm_eps
        x = embedding(ids, w["model.embed_tokens.weight"])
        attn, _ = attention(rmsnorm(x, w["model.layers.0.input_layernorm.weight"], eps), w, 0, fp32.cfg)
        assert max_error(attn, ref["attention"]) < 1e-3
        h = rmsnorm(x + attn, w["model.layers.0.post_attention_layernorm.weight"], eps)
        assert max_error(mlp(h, w, 0), ref["mlp"]) < 1e-3

    def test_logits(self, fp32, ids, ref):
        assert max_error(fp32.logits(ids), ref["logits"]) < 1e-3
