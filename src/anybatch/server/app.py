"""The HTTP API, in the style of OpenAI's: ``model`` and ``input`` in, ``data`` out.

One server runs one model, so there is one inference endpoint, named after the
model's task. It reads its body by hand instead of declaring a schema, because
the same path takes JSON and file uploads; the documentation at ``/docs`` is
generated from the model's types.
"""

import asyncio
import random
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import override

import structlog
from fastapi import FastAPI, Request, Response
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel
from pydantic_core import to_json
from starlette.exceptions import HTTPException
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from anybatch.context import RequestContext
from anybatch.engine import Engine
from anybatch.errors import (
    AnyBatchError,
    EngineStoppedError,
    InvalidInputError,
    OverloadedError,
    RequestTimeoutError,
)
from anybatch.model import InputT, ParamsT
from anybatch.server.auth import Authenticator
from anybatch.server.jobs import Job, JobRunner, JobStore, JobStoreFullError, Pace, error_entry
from anybatch.server.logs import exception_field
from anybatch.server.metrics import ServerMetrics
from anybatch.server.playground import add_playground
from anybatch.server.requests import RESERVED_FIELDS, read_request

# "object" of each entry in "data"; a task that is not here uses its own name.
_OBJECT_NAMES = {
    "detect": "detection",
    "segment": "segmentation",
    "classify": "classification",
    "predict": "prediction",
    "embeddings": "embedding",
}
_ERROR_STATUS: Mapping[type[AnyBatchError], int] = {
    InvalidInputError: 400,
    OverloadedError: 429,
    EngineStoppedError: 503,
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
    playground : bool
        Whether to serve the page for trying the model at ``/playground``.
    playground_examples : Mapping[str, Path]
        Files to offer on that page as inputs, by name. Anyone who can open
        the page can read them.
    """

    model_name: str
    authenticator: Authenticator | None = None
    max_body_bytes: int = 64 * 1024 * 1024
    access_log_sample: float = 0.01
    slow_request_seconds: float = 1.0
    jobs_per_minute: float | None = None
    playground: bool = True
    playground_examples: Mapping[str, Path] = field(default_factory=dict)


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
    """Build the application; it starts and stops the engine with itself.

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
    """
    model = engine.model
    clash = RESERVED_FIELDS & model.params_type.model_fields.keys()
    if clash:
        raise TypeError(f"{model.params_type.__name__} uses names reserved by the API: {sorted(clash)}.")
    metrics.running.set_function(lambda: engine.running_requests)
    metrics.waiting.set_function(lambda: engine.waiting_requests)
    started_at = int(time.time())
    path = f"/v1/{model.task}"
    jobs: JobRunner[InputT, ParamsT] | None = None
    if job_store is not None:
        jobs = JobRunner(
            engine,
            job_store,
            metrics,
            encode=lambda index, output: _to_json(_data_entry(index, model.task, output)),
            encode_error=lambda index, status, message: error_entry(_entry_head(index, model.task), status, message),
            pace=None if settings.jobs_per_minute is None else Pace(settings.jobs_per_minute),
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        """Keep the engine running while the server is.

        Parameters
        ----------
        app : FastAPI
            The application.

        Yields
        ------
        None
            Nothing.
        """
        async with engine:
            if jobs is None:
                yield
                return
            await jobs.start()
            try:
                yield
            finally:
                await jobs.stop()

    app = _InferenceFirst(title=f"anybatch: {settings.model_name}", lifespan=lifespan)
    app.add_middleware(_BodyLimit, max_bytes=settings.max_body_bytes)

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
        return _json_response({"status": "ok"} if engine.is_running else {"status": "stopping"}, _health_status(engine))

    @app.get("/metrics", tags=["service"])
    async def prometheus() -> Response:
        """Serve metrics in the Prometheus format.

        Returns
        -------
        Response
            Plain text.
        """
        return Response(metrics.render(), media_type="text/plain; version=0.0.4")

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
            "task": model.task,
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
        record = engine.new_request()
        inputs = 0
        client: str | None = None
        failure: Exception | None = None
        try:
            if settings.authenticator is not None:
                client = _identify(request, settings.authenticator)
                if client is None:
                    raise HTTPException(401, "Invalid API key.")
            parsed = await read_request(request, engine.parser)
            inputs = len(parsed.inputs)
            if parsed.model not in (None, settings.model_name):
                raise HTTPException(404, f"Model {parsed.model!r} is not served here; use {settings.model_name!r}.")
            if parsed.is_background:
                if jobs is None:
                    raise HTTPException(400, "Background jobs are off; the server needs the option --jobs-dir.")
                job = await jobs.submit(record.request_id, client, parsed.inputs, parsed.params)
                response = _job_response(job, status=202)
                _report(record, client, 202, inputs, time.monotonic() - began, None)
                return response
            outputs = await _unless_disconnected(
                request, engine.infer_many(parsed.inputs, parsed.params, request=record)
            )
            if outputs is None:
                response = Response(status_code=_CLIENT_CLOSED)
            else:
                body = {
                    "id": record.request_id,
                    "object": "list",
                    "created": int(time.time()),
                    "model": settings.model_name,
                    "data": [_data_entry(index, model.task, output) for index, output in enumerate(outputs)],
                    "usage": _usage(inputs, record.tokens),
                    "timings": _timings(record, time.monotonic() - began),
                }
                response = _json_response(body)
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
        except ClientDisconnect:
            response = Response(status_code=_CLIENT_CLOSED)
        except Exception as exc:
            # The client learns that it is our fault and the id to report; the
            # details are in the log.
            failure = exc
            response = _error_response(500, f"The model failed; request id {record.request_id}.")
        _report(record, client, response.status_code, inputs, time.monotonic() - began, failure)
        return response

    def _report(
        record: RequestContext,
        client: str | None,
        status: int,
        inputs: int,
        seconds: float,
        failure: Exception | None,
    ) -> None:
        """Count a finished request and log it unless it is routine.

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
        """
        metrics.requests.labels(str(status)).inc()
        metrics.duration.observe(seconds)
        if record.decode_seconds:
            metrics.decode.observe(record.decode_seconds)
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
        if status == 500:
            _logger.error("request_failed", **exception_field(failure), **fields)
        elif status in (429, 503, 504):
            _logger.warning("request_finished", error=type(failure).__name__, **fields)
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
    if settings.playground:
        add_playground(app, settings.playground_examples)

    async def find_job(request: Request, job_id: str) -> tuple[JobRunner[InputT, ParamsT], Job]:
        """Look up the job a client asks about.

        Parameters
        ----------
        request : Request
            Incoming request.
        job_id : str
            Id from the path.

        Returns
        -------
        tuple[JobRunner[InputT, ParamsT], Job]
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
            references = "#/components/schemas/{model}"
            params = model.params_type.model_json_schema(ref_template=references)
            one_input = dict(engine.parser.json_schema)
            definitions = schema.setdefault("components", {}).setdefault("schemas", {})
            for part in (params, one_input):
                definitions.update(part.pop("$defs", {}))
            schema["paths"][path]["post"]["requestBody"] = _request_body(
                settings.model_name, one_input, params, has_jobs=jobs is not None
            )
            if settings.authenticator is not None:
                # Adds the "Authorize" button to /docs.
                schema["components"]["securitySchemes"] = {"api_key": {"type": "http", "scheme": "bearer"}}
                for item, methods in schema["paths"].items():
                    if item.startswith("/v1/"):
                        for operation in methods.values():
                            operation["security"] = [{"api_key": []}]
            app.openapi_schema = schema
        return app.openapi_schema

    app.openapi = openapi
    return app


def _health_status(engine: Engine[InputT, ParamsT]) -> int:
    """Choose the status of the health check.

    Parameters
    ----------
    engine : Engine[InputT, ParamsT]
        Engine to check.

    Returns
    -------
    int
        200 if it accepts requests, otherwise 503.
    """
    return 200 if engine.is_running else 503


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


def _data_entry(index: int, task: str, output: object) -> dict[str, object]:
    """Wrap one output of the model for the ``data`` list.

    Parameters
    ----------
    index : int
        Position of the input in the request.
    task : str
        Task of the model.
    output : object
        What ``Model.run`` returned.

    Returns
    -------
    dict[str, object]
        Fields of a dict, dataclass, or pydantic model side by side with
        ``index`` and ``object``; any other value under ``output``.
    """
    if isinstance(output, BaseModel):
        fields: Mapping[str, object] = output.model_dump()
    elif is_dataclass(output) and not isinstance(output, type):
        fields = {name: getattr(output, name) for name in output.__dataclass_fields__}
    elif isinstance(output, Mapping):
        fields = output
    else:
        fields = {"output": output}
    head = _entry_head(index, task)
    return {**head, **fields, **head}


def _entry_head(index: int, task: str) -> dict[str, object]:
    """Build the fields every entry of ``data`` has.

    Parameters
    ----------
    index : int
        Position of the input in the request.
    task : str
        Task of the model.

    Returns
    -------
    dict[str, object]
        ``index`` and ``object``.
    """
    return {"index": index, "object": _OBJECT_NAMES.get(task, task)}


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
    body = to_json(
        {
            "id": job.id,
            "object": "job",
            "created": int(job.created_at),
            "finished": None if job.finished_at is None else int(job.finished_at),
            "model": job.model,
            "status": job.status.value,
            "progress": {"total": job.total, "completed": job.completed, "failed": job.failed},
        }
    )
    if results is not None:
        # The entries are JSON already; parsing thousands of them only to
        # write them again would block the event loop.
        usage = to_json(_usage(job.completed, job.tokens))
        body = b"".join((body[:-1], b',"data":[', b",".join(results), b'],"usage":', usage, b"}"))
    return Response(body, status, media_type="application/json")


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
    """
    return {
        "decode_ms": round(record.decode_seconds * 1000, 2),
        "queue_ms": round(sum(stage.queue_seconds for stage in record.stages.values()) * 1000, 2),
        "infer_ms": round(sum(stage.infer_seconds for stage in record.stages.values()) * 1000, 2),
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
    return Response(_to_json(body), status, media_type="application/json")


def _to_json(value: object) -> bytes:
    """Serialize a value, NumPy arrays and scalars included.

    Parameters
    ----------
    value : object
        Data to send.

    Returns
    -------
    bytes
        JSON; NaN and infinity become ``null``.
    """
    return to_json(value, fallback=_to_plain, inf_nan_mode="null")


def _to_plain(value: object) -> object:
    """Convert a value that JSON does not know.

    Parameters
    ----------
    value : object
        NumPy array or scalar, or a tensor of any framework.

    Returns
    -------
    object
        Lists and numbers.

    Raises
    ------
    TypeError
        If the value has no ``tolist`` method.
    """
    to_list: Callable[[], object] | None = getattr(value, "tolist", None)
    if to_list is None:
        raise TypeError(f"Cannot send a {type(value).__name__} as JSON; return dicts, lists, numbers, or arrays.")
    return to_list()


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
    model_name: str, one_input: Mapping[str, object], params: Mapping[str, object], *, has_jobs: bool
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
    return {
        "required": True,
        "content": {"application/json": body("input", many_inputs), "multipart/form-data": body("file", files)},
    }
