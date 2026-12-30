import pytest
import torch
from src.config import MODEL_DIR, ModelConfig
from src.loader import load_weights, merge_projections, weight_files
from src.quantize import quantize_model
from tests.base import ByteTokenizer, Model


def pytest_collection_modifyitems(items):
    has_weights = all(f.exists() for f in weight_files(MODEL_DIR))
    for item in items:
        folder = item.path.parent.name
        if folder not in ("integration", "gpu"):
            continue
        item.add_marker(getattr(pytest.mark, folder))
        if not has_weights:
            item.add_marker(pytest.mark.skip(reason="no weights, run: python download_model.py"))
        elif folder == "gpu" and not torch.cuda.is_available():
            item.add_marker(pytest.mark.skip(reason="needs an NVIDIA GPU"))


@pytest.fixture
def byte_tok():
    return ByteTokenizer()


@pytest.fixture
def prompt():
    return torch.tensor([[5, 17, 200, 42, 9, 101]])


@pytest.fixture(scope="session")
def tiny_cfg():
    return ModelConfig(vocab_size=260, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=8, intermediate_size=64, rms_norm_eps=1e-6,
                       rope_theta=1000000.0, tie_word_embeddings=True, eos_token_ids=(257, 258))


def hugging_face(cfg):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=cfg.vocab_size, hidden_size=cfg.hidden_size,
                         num_hidden_layers=cfg.num_hidden_layers,
                         num_attention_heads=cfg.num_attention_heads,
                         num_key_value_heads=cfg.num_key_value_heads,
                         intermediate_size=cfg.intermediate_size, rms_norm_eps=cfg.rms_norm_eps,
                         rope_parameters={"rope_type": "default", "rope_theta": cfg.rope_theta},
                         tie_word_embeddings=cfg.tie_word_embeddings, initializer_range=0.2)
    model = Qwen2ForCausalLM(config).float().eval()
    # Hugging Face starts biases at 0 and norms at 1, which would hide mistakes in either
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.normal_(std=0.2)
            elif "norm" in name:
                p.uniform_(0.5, 1.5)
    return model


def load_hugging_face(hf, cfg):
    state = {k: v.detach().clone() for k, v in hf.state_dict().items()
             if k != "lm_head.weight" or not cfg.tie_word_embeddings}
    return Model(merge_projections(state), cfg)


@pytest.fixture(scope="session")
def tiny_hf(tiny_cfg):
    return hugging_face(tiny_cfg)


@pytest.fixture(scope="session")
def tiny_fp32(tiny_hf, tiny_cfg):
    return load_hugging_face(tiny_hf, tiny_cfg)


@pytest.fixture(scope="session")
def tiny_int8(tiny_fp32):
    return Model(quantize_model(tiny_fp32.weights), tiny_fp32.cfg)


@pytest.fixture(params=["tiny_fp32", "tiny_int8"])
def tiny(request):
    return request.getfixturevalue(request.param)


@pytest.fixture(scope="session")
def device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="session")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_DIR)


@pytest.fixture(scope="session")
def fp32(device):
    return Model(load_weights(MODEL_DIR, device),
                 ModelConfig.from_json(f"{MODEL_DIR}/config.json"))


@pytest.fixture(scope="session")
def int8(fp32):
    return Model(quantize_model(fp32.weights), fp32.cfg)


@pytest.fixture(scope="session", params=["fp32", "int8"])
def model(request):
    return request.getfixturevalue(request.param)


@pytest.fixture(scope="session")
def chat_ids(tok, device):
    def encode(prompt):
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True)
        return tok(text, return_tensors="pt").input_ids.to(device)
    return encode
