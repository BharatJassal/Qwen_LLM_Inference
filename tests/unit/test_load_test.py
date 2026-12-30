import asyncio
import json
import httpx
import pytest
from benchmark.bench_app import PROMPTS, LoadTest, percentile


class TestPercentile:
    @pytest.mark.parametrize("p, expected", [(50, 100), (95, 190), (99, 198), (100, 200)])
    def test_known_values(self, p, expected):
        assert percentile(list(range(200, 0, -1)), p) == expected

    def test_one_value(self):
        assert percentile([3.0], 95) == 3.0


class TestLoadTest:
    def run(self, handler, clients, requests):
        async def go():
            async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(handler)) as client:
                test = LoadTest(client, requests, max_tokens=10)
                await test.run(clients)
                return test
        return asyncio.run(go())

    def test_sends_every_request_and_never_exceeds_the_client_count(self):
        seen, active, peak = [], 0, 0

        async def handler(request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.001)
            active -= 1
            seen.append(json.loads(request.content))
            return httpx.Response(200, text="Paris")
        test = self.run(handler, clients=4, requests=30)
        assert len(seen) == len(test.latency) == len(test.first_token) == 30
        assert peak == 4
        prompts = [body["prompt"] for body in seen]
        assert len(set(prompts)) == 30
        assert {p.split(". ", 1)[1] for p in prompts} == set(PROMPTS)
        assert all(first <= full for first, full in zip(test.first_token, test.latency))

    def test_a_failed_request_stops_the_test(self):
        with pytest.raises(httpx.HTTPStatusError):
            self.run(lambda request: httpx.Response(500), clients=1, requests=1)
