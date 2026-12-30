import dataclasses
import pytest
import torch
from src.layers import rope_tables
from src.model import decode_step
from src.quantize import quantize_model
from tests.base import Model, max_error, relative_error
from tests.conftest import hugging_face, load_hugging_face


class TestForward:
    def test_matches_hugging_face(self, tiny_hf, tiny_fp32, prompt):
        with torch.no_grad():
            ref = tiny_hf(prompt).logits
        assert max_error(tiny_fp32.logits(prompt), ref) < 1e-4

    def test_a_token_cannot_see_the_future(self, tiny, prompt):
        changed = prompt.clone()
        changed[0, -1] = 77
        a, b = tiny.logits(prompt), tiny.logits(changed)
        assert torch.equal(a[:, :-1], b[:, :-1])
        assert not torch.equal(a[:, -1], b[:, -1])

    def test_cached_steps_match_the_full_pass(self, tiny, prompt):
        full = tiny.logits(prompt)
        _, cache = tiny.step(prompt[:, :3])
        for i in range(3, prompt.shape[1]):
            logits, cache = tiny.step(prompt[:, i:i + 1], cache)
            assert max_error(logits[:, 0], full[:, i]) < 1e-4


# the head layout of each size, with two layers and a small vocabulary
BIGGER = {"1.5B": (12, 2, True), "3B": (16, 2, True), "7B": (28, 4, False)}


@pytest.fixture(scope="module", params=BIGGER)
def pair(request, tiny_cfg):
    heads, kv_heads, tied = BIGGER[request.param]
    cfg = dataclasses.replace(tiny_cfg, hidden_size=heads * 128, num_attention_heads=heads,
                              num_key_value_heads=kv_heads, head_dim=128, tie_word_embeddings=tied)
    hf = hugging_face(cfg)
    return hf, load_hugging_face(hf, cfg)


class TestBiggerModels:
    def test_matches_hugging_face(self, pair, prompt):
        hf, model = pair
        with torch.no_grad():
            ref = hf(prompt).logits
        assert relative_error(model.logits(prompt), ref) < 1e-4

    def test_int8_decoding_matches_the_full_pass(self, pair, prompt):
        model = Model(quantize_model(pair[1].weights), pair[1].cfg).with_eos()
        assert torch.equal(model.cached(prompt, 10), model.greedy(prompt, 10))


class TestDecodeStep:
    MAX_LEN = 12

    def filled_cache(self, model, prompts):
        cfg = model.cfg
        shape = (cfg.num_hidden_layers, len(prompts), cfg.num_key_value_heads, self.MAX_LEN, cfg.head_dim)
        # junk in the unused slots, which the mask has to hide
        k_cache, v_cache = torch.full(shape, 50.0), torch.full(shape, 50.0)
        for slot, p in enumerate(prompts):
            for i, (k, v) in enumerate(model.step(p)[1]):
                k_cache[i, slot, :, :p.shape[1]] = k[0]
                v_cache[i, slot, :, :p.shape[1]] = v[0]
        return k_cache, v_cache

    def test_batched_requests_match_running_alone(self, tiny):
        prompts = [torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[9, 10]])]
        new = torch.tensor([[7], [8]])
        cos, sin = rope_tables(self.MAX_LEN, tiny.cfg.head_dim, tiny.cfg.rope_theta)
        got = decode_step(new, torch.tensor([5, 2]), tiny.weights, tiny.cfg, *self.filled_cache(tiny, prompts),
                          cos, sin, torch.arange(self.MAX_LEN))
        for slot, p in enumerate(prompts):
            alone = tiny.logits(torch.cat([p, new[slot:slot + 1]], dim=1))
            assert max_error(got[slot, 0], alone[0, -1]) < 1e-4

    def test_several_tokens_per_slot_match_the_full_pass(self, tiny):
        prompts = [torch.tensor([[1, 2, 3, 4, 5]]), torch.tensor([[9, 10]])]
        new = torch.tensor([[7, 6, 11], [8, 12, 13]])
        pos = torch.tensor([5, 6, 7, 2, 3, 4])
        cos, sin = rope_tables(self.MAX_LEN, tiny.cfg.head_dim, tiny.cfg.rope_theta)
        got = decode_step(new.view(6, 1), pos, tiny.weights, tiny.cfg, *self.filled_cache(tiny, prompts),
                          cos, sin, torch.arange(self.MAX_LEN)).view(2, 3, -1)
        for slot, p in enumerate(prompts):
            alone = tiny.logits(torch.cat([p, new[slot:slot + 1]], dim=1))
            assert max_error(got[slot], alone[0, -3:]) < 1e-4


class TestGeneration:
    def test_kv_cache_does_not_change_the_output(self, tiny, prompt):
        model = tiny.with_eos()
        out = model.greedy(prompt, 40)
        assert out.shape[1] == prompt.shape[1] + 40
        assert torch.equal(model.cached(prompt, 40), out)

    def test_temperature_zero_is_greedy(self, tiny_fp32, prompt):
        assert tiny_fp32.stream(prompt, 20) == tiny_fp32.reply(prompt, 20)

    @pytest.mark.parametrize("position", [0, 1])
    def test_every_eos_id_stops_generation(self, tiny_fp32, prompt, position):
        eos = [259, 259]
        eos[position] = tiny_fp32.with_eos().reply(prompt, 1)[0]
        model = tiny_fp32.with_eos(*eos)
        assert torch.equal(model.greedy(prompt, 10), prompt)
        assert torch.equal(model.cached(prompt, 10), prompt)
        assert model.stream(prompt, 10) == []

    def test_zero_new_tokens(self, tiny_fp32, prompt):
        assert torch.equal(tiny_fp32.cached(prompt, 0), prompt)
