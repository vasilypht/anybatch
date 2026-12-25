"""Traces of requests for OpenTelemetry: ``--otlp-traces-endpoint``.

A request is one span, and its steps are the children::

    POST /v1/ocr            ├──────────────────────────────────┤
      decode                 ├───┤
      queue detect                ├──┤
      infer detect                   ├─────┤
      queue recognize                       ├──┤
      infer recognize                          ├────────┤

The engine notes the steps in the :class:`anybatch.context.RequestContext`
and knows nothing about OpenTelemetry; the spans are made here once the
request is over. So they are the same when the engine is in another process,
and a request that is not sampled costs next to nothing.

Spans carry no inputs, results, keys, or messages of exceptions.
"""

import asyncio
import importlib
import os
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING

from anybatch.config import ConfigError
from anybatch.context import RequestContext

if TYPE_CHECKING:
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SpanExporter
    from opentelemetry.trace import Span, Tracer

_NANOSECONDS = 1_000_000_000


class RequestTracer:
    """Makes spans of requests and sends them to a collector.

    The sampler, the headers for the collector, and further attributes come
    from the standard variables: ``OTEL_TRACES_SAMPLER``,
    ``OTEL_EXPORTER_OTLP_HEADERS``, ``OTEL_RESOURCE_ATTRIBUTES``. The provider
    is not made the global one, so an application around this one keeps its own.

    Parameters
    ----------
    endpoint : str
        URL of the collector for traces, over HTTP, such as
        ``http://localhost:4318/v1/traces``.
    model_name : str
        Served name of the model. Also the name of the service, unless
        ``OTEL_SERVICE_NAME`` or ``OTEL_RESOURCE_ATTRIBUTES`` gives one.
    exporter : SpanExporter | None
        Replaces the one for `endpoint`, in tests.

    Raises
    ------
    ConfigError
        If the packages for tracing are not installed, or `endpoint` is not
        an HTTP URL.
    """

    def __init__(self, endpoint: str, model_name: str, exporter: "SpanExporter | None" = None) -> None:
        if not endpoint.startswith(("http://", "https://")):
            raise ConfigError(
                "otlp_traces_endpoint (--otlp-traces-endpoint): expected a URL such as http://localhost:4318/v1/traces."
            )
        try:
            for module in ("opentelemetry.sdk.trace", "opentelemetry.exporter.otlp.proto.http.trace_exporter"):
                _ = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            raise ConfigError(f"Tracing needs {exc.name}; run: pip install 'anybatch[otel]'") from exc
        self._endpoint: str = endpoint
        self._model_name: str = model_name
        self._exporter: SpanExporter | None = exporter
        self._provider: TracerProvider | None = None
        self._tracer: Tracer | None = None

    def start(self) -> None:
        """Begin to send spans, from a thread of its own."""
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import SERVICE_NAME, Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        # Attributes given here would win over those of the variables.
        is_named = "OTEL_SERVICE_NAME" in os.environ or "service.name=" in os.environ.get(
            "OTEL_RESOURCE_ATTRIBUTES", ""
        )
        resource = Resource.create({} if is_named else {SERVICE_NAME: self._model_name})
        self._provider = TracerProvider(resource=resource, shutdown_on_exit=False)
        exporter = self._exporter or OTLPSpanExporter(endpoint=self._endpoint)
        self._provider.add_span_processor(BatchSpanProcessor(exporter))
        self._tracer = self._provider.get_tracer("anybatch")

    async def stop(self) -> None:
        """Send the spans that are left and stop."""
        provider, self._provider, self._tracer = self._provider, None, None
        if provider is not None:
            await asyncio.to_thread(provider.shutdown)

    def begin(self, path: str, headers: Mapping[str, str], record: RequestContext) -> "Span | None":
        """Start the span of a request and have the engine note its steps.

        Parameters
        ----------
        path : str
            Path of the endpoint.
        headers : Mapping[str, str]
            Headers of the request. With a ``traceparent``, the span joins the
            trace of the client, whose decision about sampling holds.
        record : RequestContext
            Record of the request; given a list for the steps.

        Returns
        -------
        Span | None
            Span to pass to :meth:`end`; ``None`` if it is not sampled.
        """
        if self._tracer is None:
            return None
        from opentelemetry import trace
        from opentelemetry.trace import SpanKind
        from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

        # An application around this one may have a span for the request.
        is_inside = trace.get_current_span().get_span_context().is_valid
        parent = None if is_inside else TraceContextTextMapPropagator().extract(headers)
        span = self._tracer.start_span(
            f"POST {path}",
            parent,
            SpanKind.INTERNAL if is_inside else SpanKind.SERVER,
            {
                "http.request.method": "POST",
                "http.route": path,
                "anybatch.model": self._model_name,
                "anybatch.request_id": record.request_id,
            },
        )
        if not span.is_recording():
            return None
        record.steps = []
        return span

    def end(self, span: "Span", record: RequestContext, *, status: int, inputs: int, error: str | None) -> None:
        """Finish the span of a request and add those of its steps.

        Parameters
        ----------
        span : Span
            Span from :meth:`begin`.
        record : RequestContext
            Record of the request.
        status : int
            HTTP status of the response.
        inputs : int
            Number of inputs, 0 if the body was not read.
        error : str | None
            Name of the exception that ended the request, if any.
        """
        if self._tracer is None:
            return
        from opentelemetry import trace
        from opentelemetry.trace import StatusCode

        inside = trace.set_span_in_context(span)
        # The steps are on the monotonic clock, which processes of one machine
        # share; spans need the time of day.
        offset = time.time() - time.monotonic()
        for step in record.steps or ():
            name = step.kind if step.stage is None else f"{step.kind} {step.stage}"
            attributes: dict[str, str | int] = {}
            if step.stage is not None:
                attributes |= {"anybatch.stage": step.stage, "anybatch.items": step.items}
            if step.batch_size is not None:
                attributes["anybatch.batch_size"] = step.batch_size
            child = self._tracer.start_span(
                name, inside, attributes=attributes, start_time=int((step.started_at + offset) * _NANOSECONDS)
            )
            child.end(int((step.ended_at + offset) * _NANOSECONDS))
        span.set_attribute("http.response.status_code", status)
        span.set_attribute("anybatch.inputs", inputs)
        if record.tokens is not None:
            span.set_attribute("anybatch.prompt_tokens", record.tokens)
        if error is not None:
            span.set_attribute("error.type", error)
        if status >= 500:
            span.set_status(StatusCode.ERROR)
        span.end()


def trace_id(span: "Span") -> str:
    """Write the id of a trace as trace viewers show it.

    Parameters
    ----------
    span : Span
        Any span of the trace.

    Returns
    -------
    str
        32 hexadecimal digits.
    """
    return f"{span.get_span_context().trace_id:032x}"
