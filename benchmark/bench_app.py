import argparse
import asyncio
import itertools
import math
import time
import httpx

PROMPTS = [
    "How does a KV cache speed up decoding?",
    "What does INT8 quantization do to model weights?",
    "What is the difference between a process and a thread?",
    "Explain how a hash table handles collisions.",
    "What is the capital of France?",
    "Describe a sunset in detail.",
]
NUMBERS = itertools.count(1)


def percentile(values, p):
    return sorted(values)[math.ceil(p / 100 * len(values)) - 1]


class LoadTest:
    def __init__(self, client, requests, max_tokens):
        self.client = client
        self.requests = requests
        self.max_tokens = max_tokens

    async def send(self, i):
        # the number keeps the prefix cache from answering repeated prompts
        body = {"prompt": f"{next(NUMBERS)}. {PROMPTS[i % len(PROMPTS)]}", "max_tokens": self.max_tokens, "temperature": 0}
        start = time.perf_counter()
        first = None
        async with self.client.stream("POST", "/generate/stream", json=body) as r:
            r.raise_for_status()
            async for _ in r.aiter_bytes():
                first = first or time.perf_counter()
        end = time.perf_counter()
        self.first_token.append((first or end) - start)
        self.latency.append(end - start)

    async def worker(self, todo):
        for i in todo:
            await self.send(i)

    async def run(self, clients):
        self.first_token, self.latency = [], []
        todo = iter(range(self.requests))
        start = time.perf_counter()
        await asyncio.gather(*[self.worker(todo) for _ in range(clients)])
        return self.requests / (time.perf_counter() - start)


def row(values):
    return " / ".join(f"{percentile(values, p):.3f}" for p in (50, 95, 99))


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=100)
    args = parser.parse_args()
    if args.requests < 100:
        print("p99 needs at least 100 requests, below that it is just the slowest one")

    async with httpx.AsyncClient(base_url=args.url, timeout=300) as client:
        await LoadTest(client, len(PROMPTS), args.max_tokens).run(1)
        print(f"{args.requests} requests per row, seconds as p50 / p95 / p99\n")
        print("| Clients | First token | Full reply | Req/s |\n|---|---|---|---|")
        for clients in args.clients:
            test = LoadTest(client, args.requests, args.max_tokens)
            rate = await test.run(clients)
            print(f"| {clients} | {row(test.first_token)} | {row(test.latency)} | {rate:.2f} |", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
