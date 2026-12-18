from transformers import AutoTokenizer
from src.detokenize import stream_text

tok = AutoTokenizer.from_pretrained("model")
texts = [
    "Hello, world! This is plain English.",
    "Hi 👋 你好世界 café",
    "Emoji run: 🚀🔥🎉👨‍👩‍👧 and math ∑∫√ done.",
    "日本語のテキストと한국어 텍스트",
    "  leading spaces\n\nnew lines\ttabs ",
]
for text in texts:
    ids = tok(text).input_ids
    pieces = list(stream_text(tok, ids))
    assert "".join(pieces) == tok.decode(ids), f"stream differs from full decode: {ascii(text)}"
    assert not any("�" in p for p in pieces), f"partial character streamed: {ascii(text)}"

# a reply cut off in the middle of an emoji still sends what it has, like a full decode
ids = tok("ok 👋").input_ids[:-1]
assert "".join(stream_text(tok, ids)) == tok.decode(ids)

# special tokens are dropped, as in the non-streaming endpoint
ids = tok("Hi there").input_ids + [tok.convert_tokens_to_ids("<|im_end|>")]
assert "".join(stream_text(tok, ids)) == "Hi there"
print("Detokenize Pass.")
