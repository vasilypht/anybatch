"""Traces of requests, with the engine in this process and in another one."""

from typing import Annotated, override

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from server_modes import ServeHttp
from structlog.testing import capture_logs

import anybatch as ab
from anybatch.config import ConfigError
from anybatch.server.app import ServerSettings
from anybatch.server.backend import LocalBackend
from anybatch.server.metrics import ServerMetrics
from anybatch.server.tracing import RequestTracer

pytestmark = pytest.mark.anyio
URL = "http://localhost:4318/v1/traces"
TRACE = "0af7651916cd43dd8448eb211c80319c"
PARENT = "b7ad6b7169203331"


class Trimmed(ab.InputDecoder):
    @override
    def decode(self, raw: object) -> object:
        return str(raw).strip()


type Text = Annotated[str, Trimmed()]


class Reader(ab.Model):
    """Two stages: a page is split into words, which are read in batches of 2."""

    task = "ocr"

    @ab.batched(max_wait_ms=0)
    def detect(self, pages: list[str]) -> list[list[str]]:
        return [page.split() for page in pages]

    @ab.batched(max_batch_size=2, max_wait_ms=0)
    def recognize(self, words: list[str]) -> list[str]:
        if "crash" in words:
            raise ValueError("private text")
        return words

    @override
    async def run(self, item: Text, params: ab.Params) -> list[str]:
        return await self.recognize.map(await self.detect(item))


def traced() -> tuple[LocalBackend, ServerSettings, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    settings = ServerSettings("reader", tracer=RequestTracer(URL, "reader", exporter), access_log_sample=1.0)
    return LocalBackend(ab.Engine(Reader()), ServerMetrics()), settings, exporter


def request_span(exporter: InMemorySpanExporter) -> tuple[ReadableSpan, list[ReadableSpan]]:
    """The span of the only request, and its steps by start."""
    spans = exporter.get_finished_spans()
    (request,) = [span for span in spans if span.name.startswith("POST")]
    steps = [span for span in spans if span is not request]
    assert request.context is not None
    for step in steps:
        assert step.parent is not None
        assert step.parent.span_id == request.context.span_id
    return request, sorted(steps, key=lambda span: (span.start_time or 0, span.end_time or 0))


async def test_request_has_a_span_for_every_step(serve_http: ServeHttp) -> None:
    backend, settings, exporter = traced()
    async with serve_http(backend, settings) as client:
        response = await client.post("/v1/ocr", json={"input": "secret words here"})
    request, steps = request_span(exporter)
    assert response.status_code == 200
    assert request.name == "POST /v1/ocr"
    assert request.kind is SpanKind.SERVER
    assert request.attributes is not None
    assert request.attributes["http.response.status_code"] == 200
    assert request.attributes["anybatch.request_id"] == response.json()["id"]
    assert request.attributes["anybatch.inputs"] == 1
    assert request.resource.attributes["service.name"] == "reader"
    assert sorted(step.name for step in steps) == [
        "decode", "infer detect", "infer recognize", "infer recognize", "queue detect",
        "queue recognize", "queue recognize",
    ]  # fmt: skip
    batches = [step.attributes for step in steps if step.name == "infer recognize"]
    assert [(batch["anybatch.items"], batch["anybatch.batch_size"]) for batch in batches if batch] == [(2, 2), (1, 1)]
    # Clocks of two kinds are compared here, hence the millisecond.
    assert request.start_time is not None
    assert request.end_time is not None
    assert all(request.start_time - 1e6 <= (step.start_time or 0) for step in steps)
    assert all((step.end_time or 0) <= request.end_time + 1e6 for step in steps)
    assert "secret" not in "".join(span.to_json() for span in (request, *steps))


async def test_span_joins_the_trace_of_the_client_and_its_id_is_logged(serve_http: ServeHttp) -> None:
    backend, settings, exporter = traced()
    headers = {"traceparent": f"00-{TRACE}-{PARENT}-01"}
    with capture_logs() as logs:
        async with serve_http(backend, settings) as client:
            _ = await client.post("/v1/ocr", json={"input": "a"}, headers=headers)
    request, _ = request_span(exporter)
    assert request.context is not None
    assert f"{request.context.trace_id:032x}" == TRACE
    assert request.parent is not None
    assert f"{request.parent.span_id:016x}" == PARENT
    (line,) = [entry for entry in logs if entry["event"] == "request_finished"]
    assert line["trace_id"] == TRACE


async def test_request_that_the_client_does_not_sample_is_not_traced(serve_http: ServeHttp) -> None:
    backend, settings, exporter = traced()
    headers = {"traceparent": f"00-{TRACE}-{PARENT}-00"}
    async with serve_http(backend, settings) as client:
        response = await client.post("/v1/ocr", json={"input": "a"}, headers=headers)
    assert response.status_code == 200
    assert exporter.get_finished_spans() == ()


async def test_failed_requests_name_the_error_but_not_its_message(serve_http: ServeHttp) -> None:
    backend, settings, exporter = traced()
    async with serve_http(backend, settings) as client:
        response = await client.post("/v1/ocr", json={"input": "crash"})
    request, steps = request_span(exporter)
    assert response.status_code == 500
    assert request.status.status_code is StatusCode.ERROR
    assert request.attributes is not None
    assert request.attributes["error.type"] == "StageError"
    assert "infer recognize" in [step.name for step in steps]
    assert "private text" not in request.to_json()


async def test_span_continues_the_one_of_an_application_around(serve_http: ServeHttp) -> None:
    backend, settings, exporter = traced()
    outer = TracerProvider().get_tracer("site").start_span("outer")
    async with serve_http(backend, settings) as client:
        with trace.use_span(outer):
            _ = await client.post("/v1/ocr", json={"input": "a"})
    request, _ = request_span(exporter)
    assert request.kind is SpanKind.INTERNAL
    assert request.parent is not None
    assert request.parent.span_id == outer.get_span_context().span_id


async def test_service_name_of_the_environment_wins(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OTEL_SERVICE_NAME", "invoices")
    _, settings, exporter = traced()
    tracer = settings.tracer
    assert tracer is not None
    tracer.start()
    record = ab.Engine(Reader()).new_request()
    span = tracer.begin("/v1/ocr", {}, record)
    assert span is not None
    tracer.end(span, record, status=200, inputs=1, error=None)
    await tracer.stop()
    assert exporter.get_finished_spans()[0].resource.attributes["service.name"] == "invoices"


def test_endpoint_must_be_a_url() -> None:
    with pytest.raises(ConfigError, match="expected a URL such as http"):
        _ = ab.create_app(Reader(), otlp_traces_endpoint="localhost:4317")
