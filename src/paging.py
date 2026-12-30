import torch

PAGE = 64  # tokens, a power of 2 because the attention kernel finds a token's page by shifting


def pages_for(tokens):
    return -(-tokens // PAGE)


class Held:
    """Tokens whose keys and values are in the cache, and the pages they are in."""

    def __init__(self, tokens, pages):
        self.tokens = tokens
        self.pages = pages


class PagedCache:
    """Keys and values in small pages, so a request only takes memory for the tokens it has.

    Requests that start the same way share their full pages. Tokens are only ever added at the end,
    so nobody writes to a page that is shared.
    """

    def __init__(self, config, tokens, device):
        self.count = pages_for(tokens)
        # page 0 is never handed out, unused rows of a step write there
        shape = (config.num_hidden_layers, self.count + 1, config.num_key_value_heads, PAGE, config.head_dim)
        self.k = torch.zeros(shape, device=device)
        self.v = torch.zeros(shape, device=device)
        self.device = device
        # low pages first
        self.free = list(range(self.count, 0, -1))
        self.users = [0] * (self.count + 1)

    def take(self, n):
        if n > len(self.free):
            raise RuntimeError("the cache has no free pages")
        pages = [self.free.pop() for _ in range(n)]
        self.share(pages)
        return pages

    def share(self, pages):
        for p in pages:
            self.users[p] += 1

    def release(self, pages):
        for p in pages:
            self.users[p] -= 1
            if not self.users[p]:
                self.free.append(p)

    def copy(self, source, target):
        for pool in (self.k, self.v):
            pool[:, target] = pool[:, source]

    def save(self, pages):
        """Moves pages to CPU memory bit for bit, so a paused request goes on as if nothing happened."""
        return tuple(pool[:, pages].cpu() for pool in (self.k, self.v))

    def load(self, pages, saved):
        for pool, data in zip((self.k, self.v), saved):
            pool[:, pages] = data.to(self.device)


class PromptCache:
    """One request's pages as the per layer cache of model.forward. Layers are read and written one at a time."""

    def __init__(self, cache, pages, start, end):
        self.cache = cache
        self.start = start
        self.old = torch.tensor(pages[:pages_for(start)], dtype=torch.long, device=cache.device)
        new = torch.arange(start, end, device=cache.device)
        self.page = torch.tensor(pages, device=cache.device)[new // PAGE]
        self.offset = new % PAGE

    def __getitem__(self, layer):
        return tuple(pool[layer][self.old].transpose(0, 1).flatten(1, 2)[None, :, :self.start]
                     for pool in (self.cache.k, self.cache.v))

    def __setitem__(self, layer, kv):
        for pool, x in zip((self.cache.k, self.cache.v), kv):
            pool[layer][self.page, :, self.offset] = x[0, :, self.start:].transpose(0, 1)
