"""The HTTP API, in the style of OpenAI's: ``model`` and ``input`` in, ``data`` out.

One server runs one model, so there is one inference endpoint, named after the
model's task. It reads its body by hand instead of declaring a schema, because
the same path takes JSON and file uploads; the documentation at ``/docs`` is
generated from the model's types.
"""

import asyncio
import random
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, override

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.openapi.utils import get_openapi
from pydantic_core import from_json
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from anybatch.context import RequestContext
from anybatch.engine import Engine, count_inputs
from anybatch.errors import (
    AnyBatchError,
    EngineStoppedError,
    InvalidInputError,
    ModelUnavailableError,
    OverloadedError,
    RequestTimeoutError,
)
from anybatch.model import InputT, ParamsT
from anybatch.server.auth import Authenticator
from anybatch.server.backend import Backend, JobService, LocalBackend
from anybatch.server.entries import encode_json
from anybatch.server.jobs import Job, JobStore, JobStoreFullError, JobStoreUnavailableError
from anybatch.server.logs import ReportedError, exception_field
from anybatch.server.metrics import ServerMetrics
from anybatch.server.playground import add_playground
from anybatch.server.requests import REGIONS_FIELD, RERANK_TASK, read_request
from anybatch.server.tracing import RequestTracer, trace_id

if TYPE_CHECKING:
    from opentelemetry.trace import Span

_ERROR_STATUS: Mapping[type[AnyBatchError], int] = {
    InvalidInputError: 400,
    OverloadedError: 429,
    EngineStoppedError: 503,
    ModelUnavailableError: 503,
    RequestTimeoutError: 504,
}
_ERROR_TYPES = {429: "rate_limit_error", 504: "timeout_error"}
_CLIENT_CLOSED = 499

_logger = structlog.get_logger("anybatch.server")


@dataclass(frozen=True, slots=True)
class ServerSettings:
    """Settings of the HTTP layer; the engine has its own.

    Attributes
    ----------
    model_name : str
        Name clients use for the model.
    authenticator : Authenticator | None
        Checks the API key of requests to ``/v1``; ``None`` leaves the API
        open.
    max_body_bytes : int
        Larger requests are rejected with 413.
    access_log_sample : float
        Share of successful requests to log, from 0 to 1. Failed and slow
        requests are always logged.
    slow_request_seconds : float
        Requests at least this long count as slow.
    jobs_per_minute : float | None
        Most inputs of background jobs to start per minute; ``None`` for no
        limit.
    docs : bool
        Whether to serve ``/docs``, ``/redoc``, ``/openapi.json``, and the
        page at ``/playground``, which cannot work without the latter.
    playground : bool
        Whether to serve the page for trying the model at ``/playground``;
        has no effect without `docs`.
    playground_examples : Mapping[str, Path]
        Files to offer on that page as inputs, by name. Anyone who can open
        the page can read them.
    tracer : RequestTracer | None
        Sends a trace of each request; the application starts and stops it.
        ``None`` turns tracing off.
    """

    model_name: str
    authenticator: Authenticator | None = None
    max_body_bytes: int = 64 * 1024 * 1024
    access_log_sample: float = 0.01
    slow_request_seconds: float = 1.0
    jobs_per_minute: float | None = None
    docs: bool = True
    playground: bool = True
    playground_examples: Mapping[str, Path] = field(default_factory=dict)
    tracer: RequestTracer | None = None


class _BodyLimit:
    """Middleware that stops reading a body once it is too large.

    It counts the bytes received, because ``Content-Length`` may be missing.

    Parameters
    ----------
    app : ASGIApp
        Application to protect.
    max_bytes : int
        Largest body allowed.
    """

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self._app: ASGIApp = app
        self._max_bytes: int = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one connection.

        Parameters
        ----------
        scope : Scope
            Connection details.
        receive : Receive
            Source of messages.
        send : Send
            Sink for messages.
        """
        received = 0

        async def limited_receive() -> Message:
            """Pass a message on, counting its body.

            Returns
            -------
            Message
                The next message.

            Raises
            ------
            HTTPException
                With status 413, if the body is too large.
            """
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self._max_bytes:
                raise HTTPException(413, f"The request is larger than {self._max_bytes} bytes.")
            return message

        await self._app(scope, limited_receive, send)


class _InferenceFirst(FastAPI):
    """An application whose inference endpoint skips the layers of FastAPI.

    Middleware, routing, and dependency handling cost more than batching and a
    light model together. The endpoint needs none of them: it reads the body
    itself and turns every failure into a response. Everything else, the
    documentation included, still goes through FastAPI.
    """

    inference: tuple[str, ASGIApp] | None = None

    @override
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Handle one connection.

        Parameters
        ----------
        scope : Scope
            Connection details.
        receive : Receive
            Source of messages.
        send : Send
            Sink for messages.
        """
        if self.inference is not None and scope["type"] == "http" and scope["method"] == "POST":
            path, handler = self.inference
            # Mounted in another application, the path starts with the mount point.
            if scope["path"].removeprefix(scope.get("root_path", "")) == path:
                await handler(scope, receive, send)
                return
        await super().__call__(scope, receive, send)


def create_app(
    engine: Engine[InputT, ParamsT],
    settings: ServerSettings,
    metrics: ServerMetrics,
    job_store: JobStore | None = None,
) -> FastAPI:
    """Build the application for an engine; it starts and stops the engine with itself.

    Parameters
    ----------
    engine : Engine[InputT, ParamsT]
        Engine that is not started yet.
    settings : ServerSettings
        HTTP settings.
    metrics : ServerMetrics
        Metrics to serve. Pass ``metrics.record_batch`` to the engine as
        ``on_batch`` to have batches counted.
    job_store : JobStore | None
        Where background jobs are kept; the application closes it. ``None``
        turns them off.

    Returns
    -------
    FastAPI
        Application for an ASGI server.

    Raises
    ------
    TypeError
        If the model has a parameter that the API reserves, such as ``input``.
    """  # noqa: DOC502  (raised by the backend)
    backend = LocalBackend(engine, metrics, job_store, jobs_per_minute=settings.jobs_per_minute)
    return create_backend_app(backend, settings)


def create_backend_app(backend: Backend, settings: ServerSettings) -> FastAPI:
    """Build the application; it starts and stops the backend with itself.

    Parameters
    ----------
    backend : Backend
        Backend that is not started yet.
    settings : ServerSettings
        HTTP settings.

    Returns
    -------
    FastAPI
        Application for an ASGI server.
    """
    task = backend.task
    metrics = backend.metrics
    jobs = backend.jobs
    started_at = int(time.time())
    path = f"/v1/{task}"

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        """Keep the backend running while the server is.

        Parameters
        ----------
        app : FastAPI
            The application.

        Yields
        ------
        None
            Nothing.
        """
        await backend.start()
        try:
            if settings.tracer is not None:
                settings.tracer.start()
            yield
        finally:
            await backend.stop()
            if settings.tracer is not None:
                await settings.tracer.stop()

    app = _InferenceFirst(
        title=f"anybatch: {settings.model_name}",
        lifespan=lifespan,
        # Without this path FastAPI serves neither /docs nor /redoc.
        openapi_url="/openapi.json" if settings.docs else None,
    )
    app.add_middleware(_BodyLimit, max_bytes=settings.max_body_bytes)

    @app.exception_handler(JobStoreUnavailableError)
    async def store_error(request: Request, exc: JobStoreUnavailableError) -> Response:
        """Tell a client that asks about a job to try again.

        Parameters
        ----------
        request : Request
            Request that failed.
        exc : JobStoreUnavailableError
            Error of the store.

        Returns
        -------
        Response
            JSON error.
        """
        return _error_response(503, str(exc))

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> Response:
        """Give errors of the framework, such as 404, the common shape.

        Parameters
        ----------
        request : Request
            Failed request.
        exc : HTTPException
            The error.

        Returns
        -------
        Response
            JSON error.
        """
        return _error_response(exc.status_code, str(exc.detail))

    @app.get("/health", tags=["service"])
    async def health() -> Response:
        """Report whether the model accepts requests.

        Returns
        -------
        Response
            Status 200, or 503 while the server stops.
        """
        return _json_response(
            {"status": "ok"} if backend.is_running else {"status": "stopping"}, _health_status(backend)
        )

    @app.get("/metrics", tags=["service"])
    async def prometheus() -> Response:
        """Serve metrics in the Prometheus format.

        Returns
        -------
        Response
            Plain text.
        """
        return Response(await backend.render_metrics(), media_type="text/plain; version=0.0.4")

    @app.get("/v1/models", tags=["inference"])
    async def models(request: Request) -> Response:
        """List the model of this server.

        Parameters
        ----------
        request : Request
            Incoming request.

        Returns
        -------
        Response
            A list with one model.
        """
        if settings.authenticator is not None and _identify(request, settings.authenticator) is None:
            return _error_response(401, "Invalid API key.")
        entry = {
            "id": settings.model_name,
            "object": "model",
            "created": started_at,
            "owned_by": "anybatch",
            "task": task,
        }
        return _json_response({"object": "list", "data": [entry]})

    async def infer(request: Request) -> Response:
        """Run the model on one or more inputs.

        Parameters
        ----------
        request : Request
            Incoming request.

        Returns
        -------
        Response
            Results in ``data``, or an error.
        """
        began = time.monotonic()
        record = RequestContext(f"{task}-{uuid.uuid4().hex}")
        span = None if settings.tracer is None else settings.tracer.begin(path, request.headers, record)
        inputs = 0
        client: str | None = None
        failure: Exception | None = None
        try:
            if settings.authenticator is not None:
                client = _identify(request, settings.authenticator)
                if client is None:
                    raise HTTPException(401, "Invalid API key.")
            parsed = await read_request(request, backend.input_format, task)
            inputs = count_inputs(parsed.inputs)
            if parsed.model not in (None, settings.model_name):
                raise HTTPException(404, f"Model {parsed.model!r} is not served here; use {settings.model_name!r}.")
            if parsed.is_background:
                if jobs is None:
                    raise HTTPException(
                        400, "Background jobs are off; the server needs the option --jobs-dir or --jobs-redis-url."
                    )
                job = await jobs.submit(record.request_id, client, parsed.inputs, parsed.params)
                response = _job_response(job, status=202)
                _report(record, client, 202, inputs, time.monotonic() - began, None, span)
                return response
            entries = await _unless_disconnected(request, backend.infer(parsed.inputs, parsed.params, record))
            if entries is None:
                response = Response(status_code=_CLIENT_CLOSED)
            else:
                head = {
                    "id": record.request_id,
                    "object": "list",
                    "created": int(time.time()),
                    "model": settings.model_name,
                }
                tail = {
                    "usage": _usage(inputs, record.tokens),
                    "timings": _timings(record, time.monotonic() - began),
                }
                body = _with_fields(head, entries[0], tail) if parsed.is_bare else _with_entries(head, entries, tail)
                response = Response(body, media_type="application/json")
                metrics.inputs.inc(inputs)
                metrics.tokens.inc(record.tokens or 0)
        except HTTPException as exc:
            response = _error_response(exc.status_code, str(exc.detail))
        except tuple(_ERROR_STATUS) as exc:
            failure = exc
            status = next(status for kind, status in _ERROR_STATUS.items() if isinstance(exc, kind))
            response = _error_response(status, str(exc))
        except JobStoreFullError as exc:
            failure = exc
            response = _error_response(429, str(exc))
        except JobStoreUnavailableError as exc:
            failure = exc
            response = _error_response(503, str(exc))
        except ClientDisconnect:
            response = Response(status_code=_CLIENT_CLOSED)
        except Exception as exc:
            # The client learns that it is our fault and the id to report; the
            # details are in the log.
            failure = exc
            response = _error_response(500, f"The model failed; request id {record.request_id}.")
        _report(record, client, response.status_code, inputs, time.monotonic() - began, failure, span)
        return response

    def _report(
        record: RequestContext,
        client: str | None,
        status: int,
        inputs: int,
        seconds: float,
        failure: Exception | None,
        span: "Span | None",
    ) -> None:
        """Count a finished request, end its span, and log it unless it is routine.

        Parameters
        ----------
        record : RequestContext
            Timings of the request.
        client : str | None
            Name of the client; ``None`` if the API is open or the key wrong.
        status : int
            HTTP status sent.
        inputs : int
            Number of inputs, 0 if the body was not read.
        seconds : float
            Total time.
        failure : Exception | None
            What went wrong in the engine or the model.
        span : Span | None
            Span of the request; ``None`` if it is not traced.
        """
        metrics.requests.labels(str(status)).inc()
        metrics.duration.observe(seconds)
        if record.decode_seconds:
            metrics.decode.observe(record.decode_seconds)
        if span is not None and settings.tracer is not None:
            settings.tracer.end(span, record, status=status, inputs=inputs, error=_error_name(failure))
        is_routine = status in (200, 202) and seconds < settings.slow_request_seconds
        if is_routine and random.random() >= settings.access_log_sample:
            return
        fields: dict[str, object] = {
            "request_id": record.request_id,
            "model": settings.model_name,
            "status": status,
            "inputs": inputs,
            **_timings(record, seconds),
        }
        if client is not None:
            fields["client"] = client
        if span is not None:
            fields["trace_id"] = trace_id(span)
        if status == 500:
            _logger.error("request_failed", **exception_field(failure), **fields)
        elif status in (429, 503, 504):
            _logger.warning("request_finished", error=_error_name(failure), **fields)
        else:
            _logger.info("request_finished", **fields)

    async def handle_inference(scope: Scope, receive: Receive, send: Send) -> None:
        """Serve the inference endpoint without FastAPI.

        Parameters
        ----------
        scope : Scope
            Connection details.
        receive : Receive
            Source of messages.
        send : Send
            Sink for messages.
        """
        response = await infer(Request(scope, receive))
        await response(scope, receive, send)

    app.inference = (path, _BodyLimit(handle_inference, settings.max_body_bytes))
    # The route documents the endpoint and answers other methods with 405.
    app.add_api_route(path, infer, methods=["POST"], tags=["inference"], response_class=Response)
    # The page builds its form from /openapi.json.
    if settings.docs and settings.playground:
        add_playground(app, settings.playground_examples)

    async def find_job(request: Request, job_id: str) -> tuple[JobService, Job]:
        """Look up the job a client asks about.

        Parameters
        ----------
        request : Request
            Incoming request.
        job_id : str
            Id from the path.

        Returns
        -------
        tuple[JobService, Job]
            The runner and the job.

        Raises
        ------
        HTTPException
            With status 401 for a wrong key, or 404 if the client has no such
            job.
        """
        client: str | None = None
        if settings.authenticator is not None:
            client = _identify(request, settings.authenticator)
            if client is None:
                raise HTTPException(401, "Invalid API key.")
        job = await jobs.find(job_id, client) if jobs is not None else None
        if jobs is None or job is None:
            raise HTTPException(404, f"There is no job {job_id!r}; finished jobs are deleted after some time.")
        return jobs, job

    async def show_job(request: Request, job_id: str) -> Response:
        """Report the progress of a background job, and its results at the end.

        Parameters
        ----------
        request : Request
            Incoming request.
        job_id : str
            Id from the answer to the inference request.

        Returns
        -------
        Response
            The job; ``data`` and ``usage`` are there once it is finished.
        """
        runner, job = await find_job(request, job_id)
        return _job_response(job, await runner.results(job) if job.finished_at is not None else None)

    async def cancel_job(request: Request, job_id: str) -> Response:
        """Cancel a background job; what is already computed stays available.

        Parameters
        ----------
        request : Request
            Incoming request.
        job_id : str
            Id from the answer to the inference request.

        Returns
        -------
        Response
            The job. A job that was finished before is returned unchanged.

        Raises
        ------
        HTTPException
            With status 404 if the job expired during the call.
        """
        runner, job = await find_job(request, job_id)
        cancelled = await runner.cancel(job)
        if cancelled is None:
            raise HTTPException(404, f"There is no job {job_id!r}; finished jobs are deleted after some time.")
        return _job_response(cancelled, await runner.results(cancelled))

    if jobs is not None:
        app.add_api_route("/v1/jobs/{job_id}", show_job, methods=["GET"], tags=["jobs"], response_class=Response)
        app.add_api_route(
            "/v1/jobs/{job_id}/cancel", cancel_job, methods=["POST"], tags=["jobs"], response_class=Response
        )

    def openapi() -> dict[str, object]:
        """Describe the API, with the body derived from the model's types.

        Returns
        -------
        dict[str, object]
            OpenAPI document.
        """
        if app.openapi_schema is None:
            schema = get_openapi(title=app.title, version="1", routes=app.routes)
            params = dict(backend.params_schema())
            one_input = dict(backend.input_format.json_schema)
            definitions = schema.setdefault("components", {}).setdefault("schemas", {})
            for part in (params, one_input):
                definitions.update(part.pop("$defs", {}))
            schema["paths"][path]["post"]["requestBody"] = _request_body(
                settings.model_name,
                one_input,
                params,
                has_jobs=jobs is not None,
                is_reranker=task == RERANK_TASK,
                has_regions=backend.input_format.takes_regions,
            )
            if settings.authenticator is not None:
                # Adds the "Authorize" button to /docs.
                schema["components"]["securitySchemes"] = {"api_key": {"type": "http", "scheme": "bearer"}}
                for item, methods in schema["paths"].items():
                    if item.startswith("/v1/"):
                        for operation in methods.values():
                            operation["security"] = [{"api_key": []}]
            app.openapi_schema = schema
        # Older versions of FastAPI put the path of a mounted application there.
        return {**app.openapi_schema, "servers": app.servers} if app.servers else app.openapi_schema

    app.openapi = openapi
    return app


def _error_name(failure: Exception | None) -> str | None:
    """Name an exception without its message, which may quote an input.

    Parameters
    ----------
    failure : Exception | None
        The exception.

    Returns
    -------
    str | None
        Name of its class, the original one if it comes from another process.
    """
    if failure is None:
        return None
    return failure.kind if isinstance(failure, ReportedError) else type(failure).__name__


def _health_status(backend: Backend) -> int:
    """Choose the status of the health check.

    Parameters
    ----------
    backend : Backend
        Backend to check.

    Returns
    -------
    int
        200 if it accepts requests, otherwise 503.
    """
    return 200 if backend.is_running else 503


async def _unless_disconnected[T](request: Request, work: Awaitable[T]) -> T | None:
    """Wait for work, but cancel it when the client goes away.

    Under load, clients that gave up would otherwise keep the model busy.

    Parameters
    ----------
    request : Request
        Request whose body has been read, so only a disconnect can follow.
    work : Awaitable[T]
        What to wait for.

    Returns
    -------
    T | None
        The result, or ``None`` if the client disconnected first.
    """

    async def disconnected() -> None:
        """Return once the client has closed the connection."""
        while (await request.receive())["type"] != "http.disconnect":
            pass

    working = asyncio.ensure_future(work)
    watching = asyncio.create_task(disconnected())
    try:
        _ = await asyncio.wait({working, watching}, return_when=asyncio.FIRST_COMPLETED)
        return working.result() if working.done() else None
    finally:
        _ = working.cancel()
        _ = watching.cancel()
        _ = await asyncio.gather(working, watching, return_exceptions=True)


def _identify(request: Request, authenticator: Authenticator) -> str | None:
    """Find out who sent a request.

    Parameters
    ----------
    request : Request
        Incoming request.
    authenticator : Authenticator
        Checks the key.

    Returns
    -------
    str | None
        Name of the client, or ``None`` if the key is missing or wrong.
    """
    return authenticator.identify(request.headers.get("authorization", ""))


def _job_response(job: Job, results: Sequence[bytes] | None = None, status: int = 200) -> Response:
    """Describe a background job.

    Parameters
    ----------
    job : Job
        The job.
    results : Sequence[bytes] | None
        JSON entries for ``data``; ``None`` leaves out ``data`` and ``usage``.
    status : int
        HTTP status.

    Returns
    -------
    Response
        JSON response.
    """
    body = {
        "id": job.id,
        "object": "job",
        "created": int(job.created_at),
        "finished": None if job.finished_at is None else int(job.finished_at),
        "model": job.model,
        "status": job.status.value,
        "progress": {"total": job.total, "completed": job.completed, "failed": job.failed},
    }
    if results is None:
        return _json_response(body, status)
    tail = {"usage": _usage(job.completed, job.tokens)}
    return Response(_with_entries(body, results, tail), status, media_type="application/json")


def _with_entries(head: Mapping[str, object], entries: Sequence[bytes], tail: Mapping[str, object]) -> bytes:
    """Write a body around results that are JSON already.

    Parsing them only to write them again would block the event loop: a job
    may have thousands.

    Parameters
    ----------
    head : Mapping[str, object]
        Fields before ``data``; at least one.
    entries : Sequence[bytes]
        JSON entries of ``data``.
    tail : Mapping[str, object]
        Fields after it; at least one.

    Returns
    -------
    bytes
        JSON object.
    """
    return b"".join((encode_json(head)[:-1], b',"data":[', b",".join(entries), b"],", encode_json(tail)[1:]))


def _with_fields(head: Mapping[str, object], entry: bytes, tail: Mapping[str, object]) -> bytes:
    """Write a body that has the fields of the only result itself, not in ``data``.

    Parameters
    ----------
    head : Mapping[str, object]
        First fields of the body.
    entry : bytes
        JSON entry of ``data``.
    tail : Mapping[str, object]
        Last fields of the body.

    Returns
    -------
    bytes
        JSON object. ``index`` and ``object`` of the entry are left out.
    """
    fields = {name: value for name, value in from_json(entry).items() if name not in ("index", "object")}
    return encode_json({**head, **fields, **tail})


def _usage(inputs: int, tokens: int | None) -> dict[str, int]:
    """Count what a request consumed.

    Parameters
    ----------
    inputs : int
        Number of inputs.
    tokens : int | None
        Tokens the model read; ``None`` if it does not count them.

    Returns
    -------
    dict[str, int]
        The inputs, and the tokens under OpenAI's names if there are any.
    """
    if tokens is None:
        return {"inputs": inputs}
    return {"inputs": inputs, "prompt_tokens": tokens, "total_tokens": tokens}


def _timings(record: RequestContext, total_seconds: float) -> dict[str, object]:
    """Summarize where the time of a request went.

    Parameters
    ----------
    record : RequestContext
        Timings of the request.
    total_seconds : float
        Time since the request arrived.

    Returns
    -------
    dict[str, object]
        Milliseconds. ``queue_ms`` and ``infer_ms`` are summed over stages.
        ``remote_ms`` is there only if the model called others.
    """
    remote = {name: round(timing.seconds * 1000, 2) for name, timing in record.remotes.items()}
    return {
        "decode_ms": round(record.decode_seconds * 1000, 2),
        "queue_ms": round(sum(stage.queue_seconds for stage in record.stages.values()) * 1000, 2),
        "infer_ms": round(sum(stage.infer_seconds for stage in record.stages.values()) * 1000, 2),
        **({"remote_ms": remote} if remote else {}),
        "total_ms": round(total_seconds * 1000, 2),
    }


def _json_response(body: object, status: int = 200) -> Response:
    """Serialize a body, NumPy arrays and scalars included.

    Parameters
    ----------
    body : object
        Data to send.
    status : int
        HTTP status.

    Returns
    -------
    Response
        JSON response; NaN and infinity become ``null``.
    """
    return Response(encode_json(body), status, media_type="application/json")


def _error_response(status: int, message: str) -> Response:
    """Build an error in OpenAI's format.

    Parameters
    ----------
    status : int
        HTTP status.
    message : str
        Explanation for the client.

    Returns
    -------
    Response
        JSON response.
    """
    kind = _ERROR_TYPES.get(status) or ("server_error" if status >= 500 else "invalid_request_error")
    response = _json_response({"error": {"message": message, "type": kind, "code": status}}, status)
    if status == 429:
        response.headers["Retry-After"] = "1"
    return response


def _request_body(
    model_name: str,
    one_input: Mapping[str, object],
    params: Mapping[str, object],
    *,
    has_jobs: bool,
    is_reranker: bool,
    has_regions: bool,
) -> dict[str, object]:
    """Describe the body of an inference request for OpenAPI.

    Parameters
    ----------
    model_name : str
        Served name, shown as an example.
    one_input : Mapping[str, object]
        Schema of one input.
    params : Mapping[str, object]
        Schema of the model's parameter class.
    has_jobs : bool
        Whether the server accepts background jobs.
    is_reranker : bool
        Whether to show that ``query`` and ``documents`` may replace ``input``.
    has_regions : bool
        Whether the inputs are images, of which a client may ask for parts.

    Returns
    -------
    dict[str, object]
        ``requestBody`` with a JSON and a multipart variant.
    """
    fields = params.get("properties")
    properties = dict(fields) if isinstance(fields, Mapping) else {}
    names = params.get("required")
    required = list(names) if isinstance(names, list) else []
    model_field = {"type": "string", "example": model_name}
    if has_jobs:
        about = "Answer 202 with the id of a job at once; ask for the result at /v1/jobs/{id}."
        properties["background"] = {"type": "boolean", "default": False, "description": about}
    if has_regions:
        box = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
        about = "Handle these parts of the only image, [x1, y1, x2, y2] in pixels, as images of their own."
        properties[REGIONS_FIELD] = {"type": "array", "items": box, "minItems": 1, "description": about}

    def body(name: str, schema: object) -> dict[str, object]:
        """Describe one variant of the body.

        Parameters
        ----------
        name : str
            Field that carries the inputs.
        schema : object
            Its schema.

        Returns
        -------
        dict[str, object]
            Media type object.
        """
        content = {"model": model_field, name: schema, **properties}
        return {"schema": {"type": "object", "properties": content, "required": [name, *required]}}

    many_inputs = {"anyOf": [one_input, {"type": "array", "items": one_input}]}
    files = {"type": "array", "items": {"type": "string", "format": "binary"}}
    json_body = body("input", many_inputs)
    if is_reranker:
        one = {"query": "What is the capital of France?", "documents": ["Berlin is in Germany.", "Paris is a capital."]}
        # As examples: a schema with two forms would leave the page at
        # /playground without a single list of fields.
        json_body["examples"] = {
            "one query": {"summary": "One query, as in the APIs of Cohere and Jina", "value": one},
            "several queries": {"summary": "Any number of queries", "value": {"input": [one, one]}},
        }
    return {"required": True, "content": {"application/json": json_body, "multipart/form-data": body("file", files)}}
