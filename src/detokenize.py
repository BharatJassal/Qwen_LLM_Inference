def stream_text(tok, token_ids):
    # a character can span tokens, so text is held back until it decodes cleanly
    ids = []
    prefix = 0
    read = 0
    for t in token_ids:
        ids.append(t)
        sent = tok.decode(ids[prefix:read], skip_special_tokens=True)
        text = tok.decode(ids[prefix:], skip_special_tokens=True)
        if len(text) > len(sent) and not text.endswith("�"):
            yield text[len(sent):]
            prefix, read = read, len(ids)
    sent = tok.decode(ids[prefix:read], skip_special_tokens=True)
    text = tok.decode(ids[prefix:], skip_special_tokens=True)
    if len(text) > len(sent):
        yield text[len(sent):]
