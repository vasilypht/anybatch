"""The Grafana dashboard asks only for metrics that a server has."""

import json
import re
from pathlib import Path

from anybatch.batcher import BatchReport
from anybatch.server.metrics import ServerMetrics

DASHBOARD = Path(__file__).parents[2] / "examples" / "monitoring" / "grafana" / "anybatch.json"


def test_dashboard_uses_only_existing_metrics() -> None:
    # The texts of the queries, wherever they are: in panels and in variables.
    text = " ".join(re.findall(r'"(?:expr|query|definition)": ("(?:[^"\\]|\\.)*")', DASHBOARD.read_text("utf-8")))
    used = set(re.findall(r"anybatch:\w+", text))

    metrics = ServerMetrics()
    metrics.requests.labels("200").inc()
    metrics.record_batch(BatchReport(stage="detect", size=1, infer_seconds=0.1, queue_seconds=[0.1]))
    exposed = set(re.findall(r"^anybatch:\w+", metrics.render().decode(), re.MULTILINE))

    assert used
    assert used <= exposed


def test_dashboard_can_be_imported_into_another_grafana() -> None:
    dashboard = json.loads(DASHBOARD.read_text("utf-8"))
    sources = {target["datasource"]["uid"] for panel in dashboard["panels"] for target in panel.get("targets", [])}
    # A fixed uid would exist only in the Grafana where the dashboard was saved.
    assert sources == {"${datasource}"}
