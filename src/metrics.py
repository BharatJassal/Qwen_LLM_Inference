from prometheus_client import Counter, Gauge, Histogram

LATENCY = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)

requests = Counter("qwen_requests", "Finished requests by outcome", ["outcome"])
generated_tokens = Counter("qwen_generated_tokens", "Tokens sent to clients")
prompt_tokens = Counter("qwen_prompt_tokens", "Prompt tokens by where they came from", ["source"])
waiting = Gauge("qwen_requests_waiting", "Requests waiting for a slot")
running = Gauge("qwen_requests_running", "Requests holding a slot")
first_token = Histogram("qwen_time_to_first_token_seconds", "Arrival to first token", buckets=LATENCY)
token_gap = Histogram("qwen_inter_token_seconds", "Gap between tokens of one request", buckets=LATENCY)
