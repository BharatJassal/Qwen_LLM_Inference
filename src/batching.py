import asyncio
import queue
import threading
import time
from collections import deque
import torch
from src import kernels, metrics
from src.model import forward, decode_step
from src.layers import rope_tables
from src.generate import sample
from src.paging import PAGE, Held, PagedCache, PromptCache, pages_for


class QueueFull(Exception):
    pass


class EngineStopped(Exception):
    pass


class AsyncQueue:
    """Carries tokens from the engine thread to a coroutine, so a waiting stream does not hold a thread."""

    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.items = asyncio.Queue()
        self.get = self.items.get

    def put(self, item):
        try:
            self.loop.call_soon_threadsafe(self.items.put_nowait, item)
        except RuntimeError:
            pass  # the server is shutting down and nobody is left to read


class Request:
    def __init__(self, prompt, max_tokens, temperature, top_p, out=None):
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.out = out or queue.Queue()
        self.count = 0
        self.last = None
        self.cancelled = False
        self.finish_reason = None
        self.held = None
        self.saved = None
        self.arrived = self.last_time = time.perf_counter()

    def __iter__(self):
        return self

    def __next__(self):
        return self.take(None if self.cancelled else self.out.get(), StopIteration)

    def __aiter__(self):
        return self

    async def __anext__(self):
        return self.take(None if self.cancelled else await self.out.get(), StopAsyncIteration)

    def take(self, item, done):
        if item is None:
            self.out.put(None)
            raise done
        if isinstance(item, Exception):
            self.out.put(None)
            raise item
        return item

    def close(self):
        self.cancelled = True
        self.out.put(None)

    def end(self, reason, item=None):
        self.finish_reason = reason
        metrics.requests.labels(reason).inc()
        self.out.put(item)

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
    n, end = 0, min(len(a), len(b))
    # comparing whole pieces is much faster than going token by token
    while n + PAGE <= end and a[n:n + PAGE] == b[n:n + PAGE]:
        n += PAGE
    while n < end and a[n] == b[n]:
        n += 1
    return n


class BatchEngine:
    """Runs up to `slots` requests at once from a cache of `cache_tokens`, by default enough for every request to be
    `max_len` long. With less, the newest requests move to CPU memory when the cache runs out."""

    def __init__(self, weights, config, slots=8, max_len=2048, chunk=256, reuse=True, max_waiting=64,
                 cache_tokens=None, width=kernels.MAX_BATCH):
        if min(slots, chunk, max_waiting, width) < 1:
            raise ValueError("slots, chunk, max_waiting and width must be at least 1")
        if cache_tokens is None:
            cache_tokens = slots * max_len
        if cache_tokens < max_len:
            raise ValueError(f"the cache must hold at least one request of {max_len} tokens")
        self.weights = weights
        self.config = config
        self.slots = slots
        self.max_len = max_len
        self.chunk = chunk
        self.reuse = reuse
        self.device = weights["model.norm.weight"].device
        self.waiting = deque()
        self.max_waiting = max_waiting
        self.changed = threading.Condition()
        self.failed = None

        # both oldest first, and everything running is older than everything paused
        self.running = []
        self.paused = []
        # what ended requests left in the cache for others to reuse, least recently used first
        self.finished = []
        self.cache = PagedCache(config, cache_tokens, self.device)

        # the INT8 kernel takes up to 8 rows, so more requests than that take turns
        self.width = min(width, slots)
        self.columns = pages_for(max_len)
        # the graphs read all of these by address, so they must stay alive
        self.inputs = torch.zeros(self.width * (2 + self.columns), dtype=torch.long, device=self.device)
        tok, self.pos, table = self.inputs.split([self.width, self.width, self.width * self.columns])
        self.tok, self.table = tok.view(-1, 1), table.view(self.width, self.columns)
        self.cos, self.sin = (t.to(self.device) for t in rope_tables(max_len, config.head_dim, config.rope_theta))
        self.positions = torch.arange(self.columns * PAGE, device=self.device)

        self.sizes = sorted({min(2 ** i, self.width) for i in range(self.width.bit_length() + 1)})
        self.steps = {b: self.compile(b) for b in self.sizes}

        threading.Thread(target=self.loop, daemon=True).start()

    def step(self, b, columns):
        return decode_step(self.tok[:b], self.pos[:b], self.weights, self.config, self.cache.k, self.cache.v,
                           self.cos, self.sin, self.positions[:columns * PAGE], self.table[:b, :columns])[:, -1, :]

    @torch.no_grad()
    def compile(self, b):
        if self.device.type != "cuda":
            return lambda: self.step(b, self.pos[:b].max().item() // PAGE + 1)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.step(b, self.columns)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits = self.step(b, self.columns)

        def replay():
            graph.replay()
            return logits
        return replay

    def submit(self, ids, max_tokens, temperature, top_p, out=None):
        if ids.shape[1] == 0:
            raise ValueError("the prompt is empty")
        if ids.shape[1] + max_tokens > self.max_len:
            raise ValueError(f"prompt plus max_tokens must fit in {self.max_len} tokens")
        req = Request(ids[0].tolist(), max_tokens, temperature, top_p, out)
        with self.changed:
            if self.failed:
                raise EngineStopped("the engine stopped after an error") from self.failed
            self.drop_waiting()
            if len(self.waiting) >= self.max_waiting:
                metrics.requests.labels("rejected").inc()
                raise QueueFull(f"{self.max_waiting} requests are already waiting")
            self.waiting.append(req)
            self.report()
            self.changed.notify()
        return req

    def drop_waiting(self):
        for req in [r for r in self.waiting if r.cancelled]:
            self.waiting.remove(req)
            req.end("cancelled")

    def finish(self, req, reason, item=None):
        (self.paused if req in self.paused else self.running).remove(req)
        held, req.held, req.saved = req.held, None, None
        used = pages_for(len(held.tokens)) if self.reuse else 0
        self.cache.release(held.pages[used:])
        if held.pages[:used]:
            self.finished.append(Held(held.tokens, held.pages[:used]))
        self.report()
        req.end(reason, item)

    def advance(self, req, token):
        if req.cancelled:
            return self.finish(req, "cancelled")
        if token in self.config.eos_token_ids:
            return self.finish(req, "stop")
        if req.count < req.max_tokens:
            req.send(token)
        if req.count >= req.max_tokens:
            return self.finish(req, "length")

    def pages_needed(self, req, tokens):
        """Pages for the whole prompt, or for what the request has by now, and one more token."""
        return pages_for(min(max(len(req.prompt), tokens) + 1, self.max_len))

    def room(self, keep=()):
        """Pages that are free or would be if ended requests were forgotten, except those in keep."""
        return self.cache.count - len({*keep, *(p for r in self.running for p in r.held.pages)})

    def make_room(self, n):
        while len(self.cache.free) < n and self.finished:
            self.cache.release(self.finished.pop(0).pages)
        return len(self.cache.free) >= n

    def longest_match(self, prompt):
        """What already holds the longest start of the prompt. The last token always runs, its logits are needed."""
        best, source = 0, None
        if self.reuse:
            for held in (*self.finished, *(r.held for r in self.running)):
                n = shared_prefix(held.tokens, prompt[:-1])
                if n > best:
                    best, source = n, held
        return best, source

    def claim(self, req):
        """Gives a new request pages for its prompt, sharing those that hold the same start. False if there is no room."""
        n, source = self.longest_match(req.prompt)
        need = self.pages_needed(req, 0)
        # a match that ends inside a page needs both that page and its copy for a moment, so it can be too much
        for n in (n, n - n % PAGE):
            match = source.pages[:pages_for(n)] if source else []
            full = n // PAGE
            if need - full <= self.room(match):
                break
        else:
            return False
        if source in self.finished:
            self.finished.remove(source)
            self.finished.append(source)
        self.cache.share(match)
        self.make_room(need - full)
        fresh = self.cache.take(need - full)
        if n % PAGE:
            self.cache.copy(match[-1], fresh[0])
            self.cache.release(match[-1:])
        req.held = Held(req.prompt[:n], match[:full] + fresh)
        metrics.prompt_tokens.labels("cache").inc(n)
        metrics.prompt_tokens.labels("computed").inc(len(req.prompt) - n)
        return True

    def pause(self, req):
        held = req.held
        try:
            req.saved = self.cache.save(held.pages[:pages_for(len(held.tokens))])
        except Exception as e:
            return self.finish(req, "error", e)
        self.running.remove(req)
        self.paused.insert(0, req)
        self.cache.release(held.pages)
        held.pages = []
        metrics.pauses.inc()

    def resume(self, req):
        need = self.pages_needed(req, len(req.held.tokens))
        if need > self.room():
            return False
        self.make_room(need)
        req.held.pages = self.cache.take(need)
        self.cache.load(req.held.pages[:pages_for(len(req.held.tokens))], req.saved)
        req.saved = None
        self.paused.remove(req)
        self.running.append(req)
        return True

    def grow(self, req):
        """Makes sure the next token has a page. The newest requests give way, so the oldest always gets to finish."""
        if len(req.held.tokens) < len(req.held.pages) * PAGE:
            return
        while not self.make_room(1):
            self.pause(self.running[-1])
            if req not in self.running:
                return
        req.held.pages += self.cache.take(1)

    def idle(self):
        """Sleeps until there is something to do."""
        with self.changed:
            while not self.waiting and not self.running and not self.paused:
                self.changed.wait()

    def admit(self):
        for req in [r for r in (*self.running, *self.paused) if r.cancelled]:
            self.finish(req, "cancelled")
        while self.paused and self.resume(self.paused[0]):
            pass
        with self.changed:
            self.drop_waiting()
            while self.waiting and not self.paused and len(self.running) < self.slots and self.claim(self.waiting[0]):
                self.running.append(self.waiting.popleft())
            self.report()

    def report(self):
        with self.changed:
            metrics.waiting.set(len(self.waiting))
            metrics.running.set(len(self.running))
            metrics.paused.set(len(self.paused))

    def prefilled(self, req):
        return len(req.held.tokens) >= len(req.prompt)

    def prefill(self):
        """Runs one chunk of the oldest unfinished prompt."""
        req = next((r for r in self.running if not self.prefilled(r)), None)
        if req is None:
            return
        try:
            held = req.held
            start = len(held.tokens)
            part = req.prompt[start:start + self.chunk]
            logits, _ = forward(torch.tensor([part], device=self.device), self.weights, self.config,
                                PromptCache(self.cache, held.pages, start, start + len(part)), last_only=True)
            held.tokens += part
            if self.prefilled(req):
                self.advance(req, req.pick(logits[0, -1]).item())
        except Exception as e:
            self.finish(req, "error", e)

    def decode(self):
        for req in list(self.running):
            if req in self.running and self.prefilled(req):
                self.grow(req)
        ready = [r for r in self.running if self.prefilled(r)]
        for i in range(0, len(ready), self.width):
            self.decode_batch(ready[i:i + self.width])

    def fill_inputs(self, reqs):
        empty = [0] * (self.width - len(reqs))
        values = [r.last for r in reqs] + empty + [len(r.held.tokens) for r in reqs] + empty
        for r in reqs:
            values += r.held.pages + [0] * (self.columns - len(r.held.pages))
        values += [0] * (len(self.inputs) - len(values))
        self.inputs.copy_(torch.tensor(values))

    def decode_batch(self, reqs):
        try:
            self.fill_inputs(reqs)
            logits = self.steps[next(b for b in self.sizes if b >= len(reqs))]()
            for req in reqs:
                req.held.tokens.append(req.last)
            picks = {}
            for row, req in enumerate(reqs):
                try:
                    picks[req] = req.pick(logits[row])
                except Exception as e:
                    self.finish(req, "error", e)
            if picks:
                for req, token in zip(picks, torch.stack(list(picks.values())).tolist()):
                    self.advance(req, token)
        except Exception as e:
            for req in reqs:
                if req in self.running:
                    self.finish(req, "error", e)

    @torch.no_grad()
    def loop(self):
        try:
            while True:
                self.idle()
                self.admit()
                self.prefill()
                self.decode()
        except Exception as e:
            self.stop(e)

    def stop(self, error):
        """Nothing can run after this, so nobody may be left waiting."""
        with self.changed:
            self.failed = error
            left = [*self.running, *self.paused, *self.waiting]
            self.running, self.paused = [], []
            self.waiting.clear()
            self.report()
        for req in left:
            req.end("error", error)
