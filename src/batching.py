import queue
import threading
import time
import torch
from src import metrics
from src.model import forward, decode_step
from src.layers import rope_tables
from src.generate import sample


class QueueFull(Exception):
    pass


class Request:
    def __init__(self, prompt, max_tokens, temperature, top_p):
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.out = queue.Queue()
        self.count = 0
        self.last = None
        self.cancelled = False
        self.finish_reason = None
        self.arrived = self.last_time = time.perf_counter()

    def __iter__(self):
        return self

    def __next__(self):
        item = None if self.cancelled else self.out.get()
        if item is None:
            self.out.put(None)
            raise StopIteration
        if isinstance(item, Exception):
            self.out.put(None)
            raise item
        return item

    def close(self):
        self.cancelled = True

    def pick(self, logits):
        return sample(logits, self.temperature, self.top_p).reshape(())

    def send(self, token):
        now = time.perf_counter()
        metric = metrics.token_gap if self.count else metrics.first_token
        metric.observe(now - self.last_time)
        metrics.generated_tokens.inc()
        self.last_time = now
        self.last = token
        self.count += 1
        self.out.put(token)


def shared_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


class BatchEngine:
    def __init__(self, weights, config, slots=8, max_len=2048, chunk=256, reuse=True, max_waiting=64):
        self.weights = weights
        self.config = config
        self.max_len = max_len
        self.chunk = chunk
        self.reuse = reuse
        self.device = weights["model.norm.weight"].device
        self.slots = [None] * slots
        self.waiting = queue.Queue(max_waiting)

        # the tokens whose keys and values each slot holds, kept after a request ends so others can reuse them
        self.tokens = [[] for _ in range(slots)]
        self.used = [0] * slots
        self.clock = 0

        shape = (config.num_hidden_layers, slots, config.num_key_value_heads, max_len, config.head_dim)
        self.k_cache = torch.zeros(shape, device=self.device)
        self.v_cache = torch.zeros(shape, device=self.device)
        self.tok = torch.zeros(slots, 1, dtype=torch.long, device=self.device)
        self.pos = torch.zeros(slots, dtype=torch.long, device=self.device)
        # the graphs read these by address, so they must stay alive
        self.cos, self.sin = (t.to(self.device) for t in rope_tables(max_len, config.head_dim, config.rope_theta))
        self.positions = torch.arange(max_len, device=self.device)

        self.sizes = sorted({min(2 ** i, slots) for i in range(slots.bit_length() + 1)})
        self.steps = {b: self.compile(b) for b in self.sizes}
        # every step writes to all slots, so slots that aren't decoding write to the last position, which no request uses
        self.parked = max_len - 1
        self.pos.fill_(self.parked)

        threading.Thread(target=self.loop, daemon=True).start()

    def step(self, b):
        logits = decode_step(self.tok[:b], self.pos[:b], self.weights, self.config, self.k_cache[:, :b],
                             self.v_cache[:, :b], self.cos, self.sin, self.positions)
        self.pos[:b].add_(1).clamp_(max=self.max_len - 1)
        return logits[:, -1, :]

    @torch.no_grad()
    def compile(self, b):
        if self.device.type != "cuda":
            return lambda: self.step(b)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.step(b)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = self.step(b)

        def replay():
            graph.replay()
            return logits
        return replay

    def submit(self, ids, max_tokens, temperature, top_p):
        if ids.shape[1] == 0:
            raise ValueError("the prompt is empty")
        if ids.shape[1] + max_tokens > self.max_len:
            raise ValueError(f"prompt plus max_tokens must fit in {self.max_len} tokens")
        req = Request(ids[0].tolist(), max_tokens, temperature, top_p)
        try:
            self.waiting.put_nowait(req)
        except queue.Full:
            metrics.requests.labels("rejected").inc()
            raise QueueFull(f"{self.waiting.maxsize} requests are already waiting") from None
        self.report()
        return req

    def finish(self, slot, reason, item=None):
        req = self.slots[slot]
        req.finish_reason = reason
        req.out.put(item)
        self.slots[slot] = None
        self.pos[slot] = self.parked
        self.clock += 1
        self.used[slot] = self.clock
        metrics.requests.labels(reason).inc()
        self.report()

    def advance(self, slot, token):
        req = self.slots[slot]
        if req.cancelled:
            return self.finish(slot, "cancelled")
        if token in self.config.eos_token_ids:
            return self.finish(slot, "stop")
        if req.count < req.max_tokens:
            req.send(token)
        if req.count >= req.max_tokens:
            return self.finish(slot, "length")
        self.tok[slot, 0] = token

    def copy(self, source, target, n):
        for cache in (self.k_cache, self.v_cache):
            cache[:, target, :, :n] = cache[:, source, :, :n]
        self.tokens[target] = self.tokens[source][:n]
        self.used[target] = self.used[source]

    def claim(self, prompt):
        """Picks a slot and fills it with the longest prefix of the prompt that any slot already holds."""
        matches = [shared_prefix(held, prompt[:-1]) if self.reuse else 0 for held in self.tokens]
        n = max(matches)
        source = matches.index(n) if n else None
        # low slots keep the batch small
        free = [s for s, r in enumerate(self.slots) if r is None]
        slot = free[0]
        spare = [s for s in free[1:] if s != source]
        if self.reuse and spare and len(self.tokens[slot]) > (n if slot == source else 0):
            oldest = min(spare, key=self.used.__getitem__)
            if self.used[oldest] < self.used[slot]:
                self.copy(slot, oldest, len(self.tokens[slot]))
        if source is not None and source != slot:
            self.copy(source, slot, n)
        self.tokens[slot] = prompt[:n]
        metrics.prompt_tokens.labels("cache").inc(n)
        metrics.prompt_tokens.labels("computed").inc(len(prompt) - n)
        return slot

    def admit(self):
        while None in self.slots:
            try:
                req = self.waiting.get(block=not any(self.slots))
            except queue.Empty:
                break
            if req.cancelled:
                metrics.requests.labels("cancelled").inc()
                continue
            self.slots[self.claim(req.prompt)] = req
        self.report()

    def report(self):
        metrics.waiting.set(self.waiting.qsize())
        metrics.running.set(sum(r is not None for r in self.slots))

    def prefilled(self, slot):
        return len(self.tokens[slot]) >= len(self.slots[slot].prompt)

    def prefill(self):
        """Runs one chunk of the oldest unfinished prompt."""
        slots = [s for s, r in enumerate(self.slots) if r and not self.prefilled(s)]
        if not slots:
            return
        slot = min(slots, key=lambda s: self.slots[s].arrived)
        req = self.slots[slot]
        if req.cancelled:
            return self.finish(slot, "cancelled")
        try:
            start = len(self.tokens[slot])
            part = req.prompt[start:start + self.chunk]
            end = start + len(part)
            cache = [(k[slot:slot + 1, :, :start], v[slot:slot + 1, :, :start])
                     for k, v in zip(self.k_cache, self.v_cache)]
            logits, cache = forward(torch.tensor([part], device=self.device), self.weights, self.config, cache,
                                    last_only=True)
            for i, (k, v) in enumerate(cache):
                self.k_cache[i, slot, :, start:end] = k[0, :, start:]
                self.v_cache[i, slot, :, start:end] = v[0, :, start:]
            self.tokens[slot] += part
            if self.prefilled(slot):
                self.pos[slot] = end
                self.advance(slot, req.pick(logits[0, -1]).item())
        except Exception as e:
            self.finish(slot, "error", e)

    def decode(self):
        active = [s for s, r in enumerate(self.slots) if r and self.prefilled(s)]
        if not active:
            return
        try:
            logits = self.steps[next(b for b in self.sizes if b > active[-1])]()
            for s in active:
                self.tokens[s].append(self.slots[s].last)
            picks = torch.stack([self.slots[s].pick(logits[s]) for s in active]).tolist()
            for s, token in zip(active, picks):
                self.advance(s, token)
        except Exception as e:
            for s in active:
                if self.slots[s] is not None:
                    self.finish(s, "error", e)

    @torch.no_grad()
    def loop(self):
        while True:
            self.admit()
            self.prefill()
            self.decode()
