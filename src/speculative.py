import torch
from src.generate import sample
from src.layers import rope_tables
from src.model import forward, decode_step


class PromptLookup:
    """Guesses the next tokens by finding where the last few appeared before."""

    def __init__(self, tokens, ngram=4):
        self.ngram = ngram
        self.tokens = []
        self.next_index = {}
        for t in tokens:
            self.add(t)

    def add(self, token):
        if len(self.tokens) >= self.ngram:
            self.next_index[tuple(self.tokens[-self.ngram:])] = len(self.tokens)
        self.tokens.append(token)

    def guess(self, count):
        start = self.next_index.get(tuple(self.tokens[-self.ngram:]))
        if start is None:
            return []
        # a match near the end repeats, so loop over it
        period = len(self.tokens) - start
        return [self.tokens[start + i % period] for i in range(count)]


class SpeculativeDecoder:
    """Checks several guessed tokens in one step and keeps the ones the model would have picked.

    One decoder runs one stream at a time.
    """

    WIDTHS = (1, 4, 8)

    def __init__(self, weights, config, temperature=0.0, top_p=1.0, ngram=4, widths=WIDTHS):
        self.weights = weights
        self.config = config
        self.temperature = temperature
        self.top_p = top_p
        self.ngram = ngram
        self.widths = widths
        self.use_graphs = True
        self.steps = self.guessed = self.accepted = 0

    def picker(self, logits):
        """Returns a function that picks the token after row i."""
        if self.temperature <= 0:
            # one trip to the GPU for the whole step
            return logits.argmax(dim=-1).tolist().__getitem__
        return lambda i: sample(logits[i], self.temperature, self.top_p).item()

    def prefill(self, ids, max_new_tokens):
        n, device = ids.shape[1], ids.device
        max_len = n + max_new_tokens + self.widths[-1]
        logits, cache = forward(ids, self.weights, self.config, last_only=True)

        shape = (self.config.num_hidden_layers, 1, self.config.num_key_value_heads, max_len, self.config.head_dim)
        self.k_cache, self.v_cache = torch.zeros(shape, device=device), torch.zeros(shape, device=device)
        for i, (k, v) in enumerate(cache):
            self.k_cache[i, :, :, :n] = k
            self.v_cache[i, :, :, :n] = v

        tables = rope_tables(max_len, self.config.head_dim, self.config.rope_theta)
        self.cos, self.sin = (t.to(device) for t in tables)
        self.positions = torch.arange(max_len, device=device)
        self.tok_pos = torch.zeros(2, self.widths[-1], dtype=torch.long, device=device)
        self.graphs = {}
        return logits[0, -1:]

    def step(self, width):
        tok, pos = self.tok_pos[:, :width]
        return decode_step(tok[:, None], pos, self.weights, self.config, self.k_cache, self.v_cache,
                           self.cos, self.sin, self.positions)[:, 0]

    def capture(self, width):
        # graph capture needs a warmup run on a side stream first
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.step(width)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = self.step(width)
        return graph, logits

    def check(self, tokens, start):
        """Logits after each token, with the first one written at cache position start."""
        width = next(w for w in self.widths if w >= len(tokens))
        padded = tokens + [0] * (self.widths[-1] - len(tokens))
        places = list(range(start, start + self.widths[-1]))
        self.tok_pos.copy_(torch.tensor([padded, places]))
        if not (self.use_graphs and self.tok_pos.is_cuda):
            return self.step(width)
        if width not in self.graphs:
            self.graphs[width] = self.capture(width)
        graph, logits = self.graphs[width]
        graph.replay()
        return logits

    @torch.no_grad()
    def stream(self, ids, max_new_tokens):
        if max_new_tokens <= 0:
            return
        eos = self.config.eos_token_ids
        lookup = PromptLookup(ids[0].tolist(), self.ngram)
        token = self.picker(self.prefill(ids, max_new_tokens))(0)
        narrow = level = min(1, len(self.widths) - 1)
        left = max_new_tokens
        while token not in eos:
            yield token
            lookup.add(token)
            left -= 1
            if left == 0:
                return

            guess = lookup.guess(min(self.widths[level] - 1, left - 1))
            pick = self.picker(self.check([token] + guess, len(lookup.tokens) - 1))
            hits = 0
            token = pick(0)
            while hits < len(guess) and token == guess[hits] and token not in eos:
                yield token
                lookup.add(token)
                left -= 1
                hits += 1
                token = pick(hits)

            self.steps += 1
            self.guessed += len(guess)
            self.accepted += hits
            if guess and hits == len(guess):
                level = min(level + 1, len(self.widths) - 1)
            elif guess and hits == 0:
                level = max(level - 1, narrow)


def greedy_speculative(token_ids, weights, config, max_new_tokens):
    generated = list(SpeculativeDecoder(weights, config).stream(token_ids, max_new_tokens))
    gen_tensor = torch.tensor([generated], dtype=token_ids.dtype, device=token_ids.device)
    return torch.cat([token_ids, gen_tensor], dim=1)
