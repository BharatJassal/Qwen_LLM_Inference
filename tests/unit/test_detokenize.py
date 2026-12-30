import pytest
from src.detokenize import stream_text


class TestStreamText:
    def pieces(self, tok, ids):
        return list(stream_text(tok, ids))

    @pytest.mark.parametrize("text", ["plain English", "Hi 👋 你好 café", "🚀🔥👨‍👩‍👧 and ∑∫√", "  spaces\n\nand\ttabs "])
    def test_characters_are_never_split(self, byte_tok, text):
        pieces = self.pieces(byte_tok, byte_tok(text).input_ids)
        assert "".join(pieces) == text
        assert not any("\ufffd" in p for p in pieces)

    def test_text_is_sent_as_soon_as_it_is_complete(self, byte_tok):
        assert self.pieces(byte_tok, byte_tok("ab👋").input_ids) == ["a", "b", "👋"]

    def test_reply_cut_mid_character_still_sends_the_rest(self, byte_tok):
        ids = byte_tok("ok 👋").input_ids[:-1]
        assert "".join(self.pieces(byte_tok, ids)) == byte_tok.decode(ids)

    def test_special_tokens_are_dropped(self, byte_tok):
        assert "".join(self.pieces(byte_tok, byte_tok("Hi").input_ids + [byte_tok.END])) == "Hi"

    def test_no_tokens(self, byte_tok):
        assert self.pieces(byte_tok, []) == []
