import pytest
import torch
from benchmark.bench_speculative import PROMPTS
from src.detokenize import stream_text
from src.quantize import memory
from tests.base import Prompts


class TestGeneration:
    def test_kv_cache_gives_the_same_tokens(self, fp32, chat_ids, device):
        n = 300 if device == "cuda" else 60
        ids = chat_ids(Prompts.UNIT_TESTS)
        assert torch.equal(fp32.greedy(ids, n), fp32.cached(ids, n))

    def test_temperature_zero_is_greedy(self, fp32, chat_ids):
        ids = chat_ids(Prompts.SUNSET)
        assert fp32.stream(ids, 30) == fp32.reply(ids, 30)

    def test_speculative_decoding_gives_the_same_tokens(self, model, chat_ids):
        ids = chat_ids(PROMPTS["Edit code"])
        decoder = model.speculative()
        tokens = list(decoder.stream(ids, 60))
        assert tokens == model.reply(ids, 60)
        assert decoder.steps < len(tokens) / 2

    def test_eos_ids_come_from_both_config_files(self, fp32):
        assert fp32.cfg.eos_token_ids == (151645, 151643)

    def test_second_eos_id_stops_generation(self, fp32, chat_ids):
        ids = chat_ids(Prompts.FRANCE)
        model = fp32.with_eos(151645, fp32.reply(ids, 1)[0])
        assert model.reply(ids, 10) == []
        assert model.stream(ids, 10) == []


class TestInt8:
    def test_model_is_about_four_times_smaller(self, fp32, int8):
        assert memory(fp32.weights)[0] / memory(int8.weights)[0] > 3.9

    def test_still_answers_correctly(self, int8, tok, chat_ids):
        assert "Paris" in tok.decode(int8.reply(chat_ids(Prompts.FRANCE), 20))


class TestTokenizer:
    @pytest.mark.parametrize("text", ["Hi 👋 你好世界 café", "🚀🔥👨‍👩‍👧 and ∑∫√", "日本語のテキストと한국어", "  spaces\n\nand\ttabs "])
    def test_streams_whole_characters(self, tok, text):
        ids = tok(text).input_ids
        pieces = list(stream_text(tok, ids))
        assert "".join(pieces) == tok.decode(ids)
        assert not any("\ufffd" in p for p in pieces)

    def test_special_tokens_are_dropped(self, tok):
        ids = tok("Hi there").input_ids + [tok.convert_tokens_to_ids("<|im_end|>")]
        assert "".join(stream_text(tok, ids)) == "Hi there"
