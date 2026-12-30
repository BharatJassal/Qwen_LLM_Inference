import json
import re
from pathlib import Path
from prometheus_client import REGISTRY
from src import metrics


class TestDashboard:
    def test_every_query_uses_a_metric_the_server_exports(self):
        metrics.requests.labels("stop")
        metrics.prompt_tokens.labels("cache")
        exported = {s.name for family in REGISTRY.collect() for s in family.samples}
        dashboard = json.loads(Path("monitoring/grafana/dashboards/engine.json").read_text())
        queries = [t["expr"] for panel in dashboard["panels"] for t in panel["targets"]]
        used = {name for q in queries for name in re.findall(r"qwen_\w+", q)}
        assert used and used <= exported
