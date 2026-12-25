"""Serve a model from Python: :func:`serve` runs a server, :func:`create_app` builds an app.

Both put together what ``anybatch serve`` does: an engine, the HTTP API, and
metrics. ``import anybatch`` must work without loading a web framework, so the
modules that need FastAPI or uvicorn are imported inside the functions.
"""

from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict, Unpack

from anybatch.batcher import BatchConfig
from anybatch.engine import Engine
from anybatch.model import InputT, Model, ParamsT
from anybatch.server.auth import Authenticator, KeyFile, SharedKey
from anybatch.server.logs import LogFormat, LogLevel, configure_logging

if TYPE_CHECKING:
    from fastapi import FastAPI


class AppOptions(TypedDict, total=False):
    """Options of :func:`create_app`, which describes them and has the defaults."""

    name: str | None
    api_key: str | None
    api_keys_file: str | PathLike[str] | None
    batch_configs: Mapping[str, BatchConfig] | None
    max_pending: int
    timeout_seconds: float
    max_decoded: int | None
    cpu_workers: int | None
    max_body_bytes: int
    access_log_sample: float
    slow_request_seconds: float
    jobs_dir: str | PathLike[str] | None
    jobs_ttl_seconds: float
    jobs_max_bytes: int
    jobs_concurrency: int | None
    jobs_per_minute: float | None
    playground: bool


def serve(
    model: Model[InputT, ParamsT],
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    log_level: Literal["debug", "info", "warning", "error"] = "info",
    log_format: Literal["json", "console"] = "json",
    **options: Unpack[AppOptions],
) -> None:
    """Serve a model over HTTP until the process is told to stop.

    The same server as ``anybatch serve``. It blocks and takes over the
    logging of the process, so call it last in a script, under
    ``if __name__ == "__main__":``::

        ab.serve(Iris(), port=8000)

    Parameters
    ----------
    model : Model[InputT, ParamsT]
        Model to serve, not loaded yet: the server calls ``load`` itself.
    host : str
        Address to listen on; ``"0.0.0.0"`` for all.
    port : int
        Port to listen on.
    log_level : Literal["debug", "info", "warning", "error"]
        Least severe level to log. ``"debug"`` adds a line for every batch and
        the messages of exceptions, which may quote a client's input.
    log_format : Literal["json", "console"]
        Lines for machines or for people.
    **options : Unpack[AppOptions]
        Any option of :func:`create_app`, such as ``api_key``.
    """
    run_app(
        create_app(model, **options),
        host=host,
        port=port,
        log_level=LogLevel(log_level),
        log_format=LogFormat(log_format),
    )


def create_app(
    model: Model[InputT, ParamsT],
    *,
    name: str | None = None,
    api_key: str | None = None,
    api_keys_file: str | PathLike[str] | None = None,
    batch_configs: Mapping[str, BatchConfig] | None = None,
    max_pending: int = 256,
    timeout_seconds: float = 60.0,
    max_decoded: int | None = None,
    cpu_workers: int | None = None,
    max_body_bytes: int = 64 * 1024 * 1024,
    access_log_sample: float = 0.01,
    slow_request_seconds: float = 1.0,
    jobs_dir: str | PathLike[str] | None = None,
    jobs_ttl_seconds: float = 24 * 3600,
    jobs_max_bytes: int = 10 * 1024**3,
    jobs_concurrency: int | None = None,
    jobs_per_minute: float | None = None,
    playground: bool = True,
) -> "FastAPI":
    """Build the HTTP API of a model as a FastAPI application.

    The model is loaded when the application starts, not here. An ASGI server
    starts it by itself, but an application mounted in another one is started
    only if the outer one is given its lifespan. Without it, requests get 503::

        iris = ab.create_app(Iris())
        site = FastAPI(lifespan=iris.router.lifespan_context)
        site.mount("/iris", iris)

    Logging is left to the surrounding program. Run one process per copy of
    the model: every worker of an ASGI server loads its own.

    Parameters
    ----------
    model : Model[InputT, ParamsT]
        Model to serve, not loaded yet.
    name : str | None
        Name of the model in the API. By default the name of its class.
    api_key : str | None
        Key that requests to ``/v1`` must carry. ``ANYBATCH_API_KEY`` is read
        only by the command line, not here.
    api_keys_file : str | PathLike[str] | None
        Instead of `api_key`: a file with a ``name: key`` line for every
        client. Edits apply without a restart.
    batch_configs : Mapping[str, BatchConfig] | None
        Limits that replace the ones in ``@batched``, by stage name.
    max_pending : int
        Unfinished inputs before answering 429.
    timeout_seconds : float
        Time limit of a request before answering 504.
    max_decoded : int | None
        Most decoded inputs in memory; see :class:`Engine` for the default.
    cpu_workers : int | None
        Threads for decoding and ``Model.offload``. By default one per core.
    max_body_bytes : int
        Larger requests are rejected with 413.
    access_log_sample : float
        Share of successful requests to log, from 0 to 1. Failed and slow
        requests are always logged.
    slow_request_seconds : float
        Requests at least this long count as slow.
    jobs_dir : str | PathLike[str] | None
        Accept background jobs and keep them in this directory, inputs of
        clients included. ``None`` turns jobs off.
    jobs_ttl_seconds : float
        How long to keep a finished job.
    jobs_max_bytes : int
        Total size of the inputs of unfinished jobs before answering 429.
    jobs_concurrency : int | None
        Inputs of jobs computed at a time. By default two full batches.
    jobs_per_minute : float | None
        Inputs of jobs started per minute, evenly. ``None`` for no limit.
    playground : bool
        Whether to serve the page for trying the model at ``/playground``.

    Returns
    -------
    FastAPI
        Application that starts and stops the engine with itself. Routes can
        be added to it as to any other.

    Raises
    ------
    TypeError
        If `model` is a class, or the model cannot be served.
    ValueError
        If an option is out of range or two options contradict each other.
    OSError
        If `api_keys_file` cannot be read or `jobs_dir` cannot be written.
    """  # noqa: DOC502  (some are raised by the parts)
    from anybatch.server.app import ServerSettings
    from anybatch.server.app import create_app as build_app
    from anybatch.server.metrics import ServerMetrics
    from anybatch.server.sqlite_jobs import SqliteJobStore

    if isinstance(model, type):
        raise TypeError(f"Pass an instance of the model, {model.__name__}(), not the class.")
    metrics = ServerMetrics()
    engine = Engine(
        model,
        batch_configs=batch_configs,
        max_pending=max_pending,
        timeout_seconds=timeout_seconds,
        cpu_workers=cpu_workers,
        max_decoded=max_decoded,
        background_limit=jobs_concurrency,
        on_batch=metrics.record_batch,
    )
    model_name = name or type(model).__name__
    settings = ServerSettings(
        model_name=model_name,
        authenticator=_authenticator(api_key, api_keys_file),
        max_body_bytes=max_body_bytes,
        access_log_sample=access_log_sample,
        slow_request_seconds=slow_request_seconds,
        jobs_per_minute=jobs_per_minute,
        playground=playground,
    )
    job_store = None
    if jobs_dir is not None:
        job_store = SqliteJobStore(
            Path(jobs_dir), model_name, ttl_seconds=jobs_ttl_seconds, max_input_bytes=jobs_max_bytes
        )
    return build_app(engine, settings, metrics, job_store)


def run_app(app: "FastAPI", *, host: str, port: int, log_level: LogLevel, log_format: LogFormat) -> None:
    """Run an application from :func:`create_app` until the process is told to stop.

    Parameters
    ----------
    app : FastAPI
        Application to run.
    host : str
        Address to listen on.
    port : int
        Port to listen on.
    log_level : LogLevel
        Least severe level to log.
    log_format : LogFormat
        Rendering of a line.
    """
    import uvicorn

    configure_logging(log_level, log_format)
    # Uvicorn's own access log is off: ours has the timings and the sampling.
    # Not uvloop: its clock ticks once per millisecond, which hides the timings
    # of fast models, and it was no faster here (3350 against 3815 requests per
    # second for a no-op model, 100 clients, 2 cores).
    uvicorn.run(app, host=host, port=port, loop="asyncio", log_config=None, access_log=False)


def _authenticator(api_key: str | None, api_keys_file: str | PathLike[str] | None) -> Authenticator | None:
    """Choose how requests are authenticated.

    Parameters
    ----------
    api_key : str | None
        One key for everybody.
    api_keys_file : str | PathLike[str] | None
        File with a key for every client.

    Returns
    -------
    Authenticator | None
        ``None`` if neither is set: the API is open.

    Raises
    ------
    ValueError
        If both are set or the key is empty. The message names the options of
        the command line too, because it uses this function.
    """
    if api_keys_file is not None:
        if api_key is not None:
            # Otherwise a forgotten ANYBATCH_API_KEY would keep working after
            # its owner is removed from the file.
            raise ValueError(
                "api_key (--api-key, ANYBATCH_API_KEY) and api_keys_file (--api-keys-file) exclude each other; "
                + "move the key into the file."
            )
        return KeyFile(Path(api_keys_file))
    if api_key is None:
        return None
    if not api_key:
        raise ValueError("api_key (--api-key) is empty; give a key, or leave the option out for an open API.")
    return SharedKey(api_key)
