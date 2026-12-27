"""Serve a model from Python: :func:`serve` runs a server, :func:`create_app` builds an app.

``anybatch serve`` is made of the same parts. ``import anybatch`` must work
without loading a web framework, so the modules that need FastAPI or uvicorn
are imported inside the functions.
"""

import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Unpack

import structlog

from anybatch.banner import print_server_banner
from anybatch.config import (
    AppOptions,
    ConfigError,
    EngineMode,
    ServeOptions,
    ServerConfig,
    Settings,
    batch_configs,
    load_settings,
)
from anybatch.engine import Engine
from anybatch.loading import create_model
from anybatch.model import InputT, Model, ParamsT
from anybatch.server.auth import Authenticator, KeyFile, SharedKey
from anybatch.server.logs import configure_logging

if TYPE_CHECKING:
    from fastapi import FastAPI

    from anybatch.server.app import ServerSettings
    from anybatch.server.backend import LocalBackend
    from anybatch.server.jobs import JobStore

_logger = structlog.get_logger("anybatch.server")


def serve(
    model: Model[InputT, ParamsT] | Callable[..., Model[InputT, ParamsT]], **options: Unpack[ServeOptions]
) -> None:
    """Serve a model over HTTP until the process is told to stop.

    The same server as ``anybatch serve``. It blocks and takes over the
    logging of the process, so call it last in a script, under
    ``if __name__ == "__main__":``::

        ab.serve(Iris, port=8000)

    The arguments are defaults: a YAML file (``config`` or
    ``ANYBATCH_CONFIG``) overrides them, and ``ANYBATCH_*`` variables override
    both, so an image can be configured without changing its code.

    Parameters
    ----------
    model : Model[InputT, ParamsT] | Callable[..., Model[InputT, ParamsT]]
        Class of the model, or a function that creates it: the arguments then
        come from ``ANYBATCH_MODEL_*`` and ``options`` in YAML. A ready
        instance keeps the arguments it was created with.
    **options : Unpack[ServeOptions]
        Settings, described in :class:`anybatch.config.ServeOptions`.
    """
    settings = load_settings(options, os.environ)
    configure_logging(settings.server.log_level, settings.server.log_format)
    prepare_server(model, settings)()


def create_app(
    model: Model[InputT, ParamsT] | Callable[..., Model[InputT, ParamsT]], **options: Unpack[AppOptions]
) -> "FastAPI":
    """Build the HTTP API of a model as a FastAPI application.

    The weights are loaded when the application starts, not here. An ASGI
    server starts it by itself, but an application mounted in another one is
    started only if the outer one is given its lifespan. Without it, requests
    get 503::

        iris = ab.create_app(Iris)
        site = FastAPI(lifespan=iris.router.lifespan_context)
        site.mount("/iris", iris)

    YAML and variables override the arguments, as for :func:`serve`. Logging,
    the host, and the port are left to the surrounding program. Run one
    process per copy of the model: every worker of an ASGI server loads its
    own.

    Parameters
    ----------
    model : Model[InputT, ParamsT] | Callable[..., Model[InputT, ParamsT]]
        Class of the model, a function that creates it, or a ready instance;
        see :func:`serve`.
    **options : Unpack[AppOptions]
        Settings, described in :class:`anybatch.config.AppOptions`.

    Returns
    -------
    FastAPI
        Application that starts and stops the engine with itself. Routes can
        be added to it as to any other.

    Raises
    ------
    TypeError
        If an option has no effect here, such as ``port``.
    """
    foreign = options.keys() - AppOptions.__annotations__.keys()
    if foreign:
        raise TypeError(f"create_app does not take {', '.join(sorted(foreign))}.")
    from anybatch.server.app import create_backend_app

    settings = load_settings(options, os.environ)
    backend, model_name = _build_backend(model, settings)
    return create_backend_app(backend, http_settings(settings.server, model_name))


def prepare_server(
    model: Model[InputT, ParamsT] | Callable[..., Model[InputT, ParamsT]],
    settings: Settings,
    *,
    name: str | None = None,
    implied: Mapping[str, str] | None = None,
) -> Callable[[], None]:
    """Create the model and check everything that can be wrong with the settings.

    Parameters
    ----------
    model : Model[InputT, ParamsT] | Callable[..., Model[InputT, ParamsT]]
        The model or what creates it.
    settings : Settings
        Settings of all sources.
    name : str | None
        Name in the API unless the settings have one. By default the name of
        the class.
    implied : Mapping[str, str] | None
        Options that follow from the name of the model.

    Returns
    -------
    Callable[[], None]
        Loads the model and serves it until the process is told to stop.

    Raises
    ------
    ConfigError
        If the engine cannot run as the settings say.
    """
    from anybatch.server.app import create_backend_app
    from anybatch.server.backend import ApiSetup

    config = settings.server
    count = config.api_server_count
    if count > 1 and config.engine is EngineMode.THREAD:
        raise ConfigError(
            "api_server_count (--api-server-count) above 1 needs engine: process (--engine process); "
            + "the servers cannot share a thread."
        )
    has_own_process = count > 1 or config.engine is EngineMode.PROCESS
    if has_own_process and sys.platform == "win32":
        raise ConfigError(
            "engine: process (--engine process) and several API servers do not work on Windows; use WSL or one process."
        )
    backend, model_name = _build_backend(model, settings, name=name, implied=implied)
    # Also checks the keys, which the API servers would find out too late.
    http = http_settings(config, model_name)
    if not has_own_process:
        app = create_backend_app(backend, http)
        return _with_banner(lambda: _run_app(app, config), config, model_name, backend)

    from anybatch.server.processes import run_processes

    setup = ApiSetup.of(backend, config, model_name)
    return _with_banner(lambda: run_processes(backend, setup, count), config, model_name, backend)


def _with_banner(
    run: Callable[[], None], config: ServerConfig, model_name: str, backend: "LocalBackend[InputT, ParamsT]"
) -> Callable[[], None]:
    """Show the banner before the server starts.

    Parameters
    ----------
    run : Callable[[], None]
        Serves until the process is told to stop.
    config : ServerConfig
        Settings of the server.
    model_name : str
        Name of the model in the API.
    backend : LocalBackend[InputT, ParamsT]
        Backend that runs the model.

    Returns
    -------
    Callable[[], None]
        Does both.
    """

    def run_with_banner() -> None:
        """Print the banner, then serve."""
        print_server_banner(config, model_name, backend.task, prepares_ahead=backend.prepares_ahead)
        run()

    return run_with_banner


def http_settings(config: ServerConfig, model_name: str) -> "ServerSettings":
    """Choose the settings of the HTTP layer.

    Parameters
    ----------
    config : ServerConfig
        Settings of the server.
    model_name : str
        Name clients use for the model.

    Returns
    -------
    ServerSettings
        Settings of the HTTP layer. Reads the file with the API keys.
    """
    from anybatch.server.app import ServerSettings
    from anybatch.server.playground import find_examples
    from anybatch.server.tracing import RequestTracer

    return ServerSettings(
        model_name=model_name,
        authenticator=_authenticator(config.api_key, config.api_keys_file),
        max_body_bytes=config.max_body_mb * 1024 * 1024,
        access_log_sample=config.access_log_sample,
        slow_request_seconds=config.slow_request_ms / 1000,
        jobs_per_minute=config.jobs_rpm,
        docs=config.docs,
        playground=config.playground,
        playground_examples=find_examples(config.playground_examples),
        tracer=None if config.otlp_traces_endpoint is None else RequestTracer(config.otlp_traces_endpoint, model_name),
    )


def _build_backend(
    model: Model[InputT, ParamsT] | Callable[..., Model[InputT, ParamsT]],
    settings: Settings,
    *,
    name: str | None = None,
    implied: Mapping[str, str] | None = None,
) -> "tuple[LocalBackend[InputT, ParamsT], str]":
    """Put the model, the engine, and the job store together.

    Parameters
    ----------
    model : Model[InputT, ParamsT] | Callable[..., Model[InputT, ParamsT]]
        The model or what creates it.
    settings : Settings
        Settings of all sources.
    name : str | None
        Name in the API unless the settings have one.
    implied : Mapping[str, str] | None
        Options that follow from the name of the model.

    Returns
    -------
    tuple[LocalBackend[InputT, ParamsT], str]
        Backend that is not started, and the name of the model in the API.
    """
    from anybatch.server.backend import LocalBackend
    from anybatch.server.metrics import ServerMetrics

    if settings.environment:
        # Without the values, which may be secrets.
        _logger.info("settings_from_environment", variables=settings.environment)
    if settings.unknown_environment:
        _logger.warning("unknown_environment_variables", variables=settings.unknown_environment)
    given = settings.model_options(implied)
    if isinstance(model, Model):
        instance = model
        if given:
            _logger.warning(
                "model_options_ignored",
                options=sorted(given),
                hint="The model was created in code; pass its class to serve or create_app.",
            )
    else:
        instance = create_model(model, given)
    config = settings.server
    model_name = config.served_model_name or name or type(instance).__name__
    metrics = ServerMetrics()
    engine = Engine(
        instance,
        batch_configs=batch_configs(instance, settings.sources),
        max_pending=config.max_pending,
        timeout_seconds=config.timeout,
        cpu_workers=config.cpu_workers,
        max_decoded=config.max_decoded,
        background_limit=config.jobs_concurrency,
        prepare_ahead=config.prepare_ahead,
        on_batch=metrics.record_batch,
    )
    return LocalBackend(engine, metrics, _job_store(config, model_name), jobs_per_minute=config.jobs_rpm), model_name


def _job_store(config: ServerConfig, model_name: str) -> "JobStore | None":
    """Open the store of background jobs.

    Parameters
    ----------
    config : ServerConfig
        Says where they are kept.
    model_name : str
        Name of the model in the API.

    Returns
    -------
    JobStore | None
        ``None`` if background jobs are off.

    Raises
    ------
    ConfigError
        If two places are given, or the package for Redis is not installed.
    """
    ttl_seconds = config.jobs_ttl_hours * 3600
    max_input_bytes = config.jobs_max_mb * 1024 * 1024
    if config.jobs_redis_url is None:
        if config.jobs_dir is None:
            return None
        from anybatch.server.sqlite_jobs import SqliteJobStore

        return SqliteJobStore(config.jobs_dir, model_name, ttl_seconds=ttl_seconds, max_input_bytes=max_input_bytes)
    if config.jobs_dir is not None:
        raise ConfigError("jobs_dir (--jobs-dir) and jobs_redis_url (--jobs-redis-url) exclude each other.")
    try:
        from anybatch.server.redis_jobs import RedisJobStore
    except ModuleNotFoundError as exc:
        raise ConfigError(f"Jobs in Redis need {exc.name}; run: pip install 'anybatch[redis]'") from exc
    return RedisJobStore(config.jobs_redis_url, model_name, ttl_seconds=ttl_seconds, max_input_bytes=max_input_bytes)


def _run_app(app: "FastAPI", config: ServerConfig) -> None:
    """Run an application until the process is told to stop.

    Parameters
    ----------
    app : FastAPI
        Application from :func:`anybatch.server.app.create_backend_app`.
    config : ServerConfig
        Has the address to listen on.
    """
    import uvicorn

    # Uvicorn's own access log is off: ours has the timings and the sampling.
    # Not uvloop: its clock ticks once per millisecond, which hides the timings
    # of fast models, and it was no faster here (3350 against 3815 requests per
    # second for a no-op model, 100 clients, 2 cores).
    uvicorn.run(app, host=config.host, port=config.port, loop="asyncio", log_config=None, access_log=False)


def _authenticator(api_key: str | None, api_keys_file: Path | None) -> Authenticator | None:
    """Choose how requests are authenticated.

    Parameters
    ----------
    api_key : str | None
        One key for everybody.
    api_keys_file : Path | None
        File with a key for every client.

    Returns
    -------
    Authenticator | None
        ``None`` if neither is set: the API is open.

    Raises
    ------
    ConfigError
        If both are set or the key is empty.
    """
    if api_keys_file is not None:
        if api_key is not None:
            # Otherwise a forgotten ANYBATCH_API_KEY would keep working after
            # its owner is removed from the file.
            raise ConfigError(
                "api_key (--api-key, ANYBATCH_API_KEY) and api_keys_file (--api-keys-file, ANYBATCH_API_KEYS_FILE) "
                + "exclude each other; move the key into the file."
            )
        return KeyFile(api_keys_file)
    if api_key is None:
        return None
    if not api_key:
        raise ConfigError(
            "api_key (--api-key, ANYBATCH_API_KEY) is empty; give a key, or leave it out for an open API."
        )
    return SharedKey(api_key)
