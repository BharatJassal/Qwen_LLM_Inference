def stream_text(tok, token_ids):
    """Turns a stream of token ids into text pieces. Decoding each token alone breaks characters
    that span tokens (an emoji is often two), so it decodes a short window and holds back
    text until it no longer ends in a partial character."""
    ids = []
    prefix = 0  # start of the window that gets decoded
    read = 0    # tokens before this have been sent
    for t in token_ids:
        ids.append(t)
        sent = tok.decode(ids[prefix:read], skip_special_tokens=True)
        text = tok.decode(ids[prefix:], skip_special_tokens=True)
        if len(text) > len(sent) and not text.endswith("�"):
            yield text[len(sent):]
            prefix, read = read, len(ids)
    # a reply cut off mid character still sends what it has
    sent = tok.decode(ids[prefix:read], skip_special_tokens=True)
    text = tok.decode(ids[prefix:], skip_special_tokens=True)
    if len(text) > len(sent):
        yield text[len(sent):]
