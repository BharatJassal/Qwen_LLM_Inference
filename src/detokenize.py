class TextStream:
    """Turns tokens into text. A character can span tokens, so text is held back until it decodes cleanly."""

    def __init__(self, tok):
        self.tok = tok
        self.ids = []
        self.prefix = 0
        self.read = 0

    def new_text(self):
        sent = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=True)
        return self.tok.decode(self.ids[self.prefix:], skip_special_tokens=True)[len(sent):]

    def push(self, token):
        self.ids.append(token)
        text = self.new_text()
        if not text or text.endswith("\ufffd"):
            return ""
        self.prefix, self.read = self.read, len(self.ids)
        return text


def stream_text(tok, token_ids):
    stream = TextStream(tok)
    for t in token_ids:
        if text := stream.push(t):
            yield text
    if text := stream.new_text():
        yield text
