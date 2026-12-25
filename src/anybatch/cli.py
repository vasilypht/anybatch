"""Command line: ``anybatch serve <model>`` and ``anybatch bench <files>``."""

import asyncio
import json
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from anybatch.batcher import BatchConfig
from anybatch.bench import LevelResult, Payload, file_payload, find_endpoint, json_payload, run_level
from anybatch.engine import Engine
from anybatch.errors import AnyBatchError
from anybatch.loading import ModelLoadError, create_model, parse_options, resolve_model
from anybatch.model import Model
from anybatch.server.app import ServerSettings, create_app
from anybatch.server.auth import Authenticator, KeyFile, SharedKey
from anybatch.server.jobs import JobStore
from anybatch.server.logs import LogFormat, LogLevel, configure_logging
from anybatch.server.metrics import ServerMetrics
from anybatch.server.sqlite_jobs import SqliteJobStore

app = typer.Typer(no_args_is_help=True, add_completion=False, pretty_exceptions_enable=False)


@app.callback()
def main() -> None:
    """Serve models that are not LLMs, batching concurrent requests."""


@app.command("version")
def show_version() -> None:
    """Print the installed version."""
    typer.echo(version("anybatch"))


@app.command(context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def serve(
    context: typer.Context,
    model: Annotated[
        str,
        typer.Argument(
            help="Preset (yolo, easyocr, paddleocr, timm, embeddings, sklearn, onnx), file (yolo11n.pt, model.onnx), or file.py:Class."
        ),
    ],
    host: Annotated[str, typer.Option(help="Address to listen on; 0.0.0.0 for all.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    served_model_name: Annotated[str | None, typer.Option(help="Name in the API. Default: from the model.")] = None,
    api_key: Annotated[
        str | None, typer.Option(envvar="ANYBATCH_API_KEY", help="Require this key for /v1.", show_envvar=True)
    ] = None,
    api_keys_file: Annotated[
        Path | None,
        typer.Option(
            envvar="ANYBATCH_API_KEYS_FILE",
            help="Instead of --api-key: a key for each client, one 'name: key' per line. Edits apply at once.",
            show_envvar=True,
        ),
    ] = None,
    max_batch_size: Annotated[
        list[str] | None, typer.Option(help="N for all stages or STAGE=N for one; repeatable.")
    ] = None,
    max_wait_ms: Annotated[
        list[str] | None, typer.Option(help="MS for all stages or STAGE=MS for one; repeatable.")
    ] = None,
    max_pending: Annotated[int, typer.Option(min=1, help="Unfinished inputs before answering 429.")] = 256,
    timeout: Annotated[float, typer.Option(min=0.001, help="Seconds before answering 504.")] = 60.0,
    max_decoded: Annotated[int | None, typer.Option(min=1, help="Decoded images kept in memory.")] = None,
    max_body_mb: Annotated[int, typer.Option(min=1, help="Largest request, in MB.")] = 64,
    cpu_workers: Annotated[int | None, typer.Option(min=1, help="Threads for decoding. Default: CPU cores.")] = None,
    jobs_dir: Annotated[
        Path | None, typer.Option(help="Accept background jobs and keep them in this directory.")
    ] = None,
    jobs_ttl_hours: Annotated[float, typer.Option(min=0, help="Hours to keep a finished job.")] = 24.0,
    jobs_max_mb: Annotated[int, typer.Option(min=1, help="Inputs of unfinished jobs, in MB; then 429.")] = 10240,
    jobs_concurrency: Annotated[
        int | None, typer.Option(min=1, help="Inputs of jobs computed at a time. Default: two full batches.")
    ] = None,
    jobs_rpm: Annotated[
        float | None, typer.Option(min=0.001, help="Inputs of jobs started per minute, evenly. Default: no limit.")
    ] = None,
    log_level: Annotated[LogLevel, typer.Option(help="debug also logs every batch.")] = LogLevel.INFO,
    log_format: Annotated[LogFormat, typer.Option(help="json or console.")] = LogFormat.JSON,
    access_log_sample: Annotated[float, typer.Option(min=0, max=1, help="Share of successful requests to log.")] = 0.01,
    slow_request_ms: Annotated[float, typer.Option(min=0, help="Always log requests this slow.")] = 1000,
    playground: Annotated[bool, typer.Option(help="Serve a page for trying the model at /playground.")] = True,
) -> None:
    """Serve one model over HTTP.

    Options that are not listed here go to the model: `--weights best.pt`
    becomes the `weights` argument of the model.
    """  # noqa: DOC101, DOC103
    # The rules are off because Typer prints the docstring as the command's
    # help, and each option already documents itself.
    try:
        target = resolve_model(model)
        instance = create_model(target.factory, {**target.options, **parse_options(context.args)})
        metrics = ServerMetrics()
        engine = Engine(
            instance,
            batch_configs=_batch_configs(instance, max_batch_size or [], max_wait_ms or []),
            max_pending=max_pending,
            timeout_seconds=timeout,
            cpu_workers=cpu_workers,
            max_decoded=max_decoded,
            background_limit=jobs_concurrency,
            on_batch=metrics.record_batch,
        )
        model_name = served_model_name or target.name
        settings = ServerSettings(
            model_name=model_name,
            authenticator=_authenticator(api_key, api_keys_file),
            max_body_bytes=max_body_mb * 1024 * 1024,
            access_log_sample=access_log_sample,
            slow_request_seconds=slow_request_ms / 1000,
            jobs_per_minute=jobs_rpm,
            playground=playground,
        )
        job_store: JobStore | None = None
        if jobs_dir is not None:
            job_store = SqliteJobStore(
                jobs_dir,
                model_name,
                ttl_seconds=jobs_ttl_hours * 3600,
                max_input_bytes=jobs_max_mb * 1024 * 1024,
            )
        server = create_app(engine, settings, metrics, job_store)
    except (AnyBatchError, OSError, TypeError, ValueError) as exc:
        if log_level is LogLevel.DEBUG:
            raise
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    configure_logging(log_level, log_format)
    # Uvicorn's own access log is off: ours has the timings and the sampling.
    # Not uvloop: its clock ticks once per millisecond, which hides the timings
    # of fast models, and it was no faster here (3350 against 3815 requests per
    # second for a no-op model, 100 clients, 2 cores).
    uvicorn.run(server, host=host, port=port, loop="asyncio", log_config=None, access_log=False)


@app.command()
def bench(
    files: Annotated[list[Path] | None, typer.Argument(exists=True, dir_okay=False, help="Files to send.")] = None,
    url: Annotated[str, typer.Option(help="Address of a running server.")] = "http://127.0.0.1:8000",
    text: Annotated[
        list[str] | None, typer.Option("--input", help="JSON or text to send instead of files; repeatable.")
    ] = None,
    param: Annotated[list[str] | None, typer.Option(help="Model parameter, name=value; repeatable.")] = None,
    concurrency: Annotated[str, typer.Option(help="Numbers of clients to try.")] = "1,8,32",
    seconds: Annotated[float, typer.Option(min=0.1, help="Duration of each measurement.")] = 10.0,
    api_key: Annotated[str | None, typer.Option(envvar="ANYBATCH_API_KEY", help="Key of the server.")] = None,
    output: Annotated[Path | None, typer.Option(help="Also write the results to this JSON file.")] = None,
) -> None:
    """Load a running server and measure throughput, latency, and batch sizes.

    To see what batching gives, run it against a server with the default
    settings and against one started with `--max-batch-size 1`.
    """  # noqa: DOC101, DOC103
    try:
        params = dict(_split_param(value) for value in param or [])
        payloads = [file_payload(path, params) for path in files or []]
        payloads += [json_payload(value, params) for value in text or []]
        if not payloads:
            raise ValueError("Nothing to send; give files, or --input for models that take text or numbers.")
        levels = [int(level) for level in concurrency.split(",")]
        if min(levels) < 1:
            raise ValueError("--concurrency must be positive numbers, such as 1,8,32.")
        name, results = asyncio.run(_measure(url, payloads, levels, seconds, api_key))
    except (AnyBatchError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    Console().print(results_table(name, results))
    if output is not None:
        _ = output.write_text(json.dumps({"model": name, "levels": [asdict(result) for result in results]}, indent=2))


async def _measure(
    url: str, payloads: list[Payload], levels: list[int], seconds: float, api_key: str | None
) -> tuple[str, list[LevelResult]]:
    """Run every level, one after another.

    Parameters
    ----------
    url : str
        Address of the server.
    payloads : list[Payload]
        Requests to send.
    levels : list[int]
        Numbers of clients.
    seconds : float
        Duration of each measurement.
    api_key : str | None
        Key of the server.

    Returns
    -------
    tuple[str, list[LevelResult]]
        Name of the model and the results in the order of `levels`.
    """
    name, path = await find_endpoint(url, api_key)
    results: list[LevelResult] = []
    for level in levels:
        typer.echo(f"{level} clients for {seconds:g} s ...", err=True)
        results.append(await run_level(url, path, payloads, concurrency=level, seconds=seconds, api_key=api_key))
    return name, results


def results_table(title: str, results: list[LevelResult]) -> Table:
    """Lay out results for the terminal.

    Parameters
    ----------
    title : str
        Heading of the table.
    results : list[LevelResult]
        One row each.

    Returns
    -------
    Table
        The table.
    """
    table = Table(title=title)
    for heading in (
        "clients",
        "req/s",
        "p50 ms",
        "p95 ms",
        "p99 ms",
        "mean batch",
        "model busy",
        "CPU cores",
        "errors",
    ):
        table.add_column(heading, justify="right")
    for result in results:
        stages = result.stages.items()
        table.add_row(
            str(result.concurrency),
            f"{result.requests_per_second:.3g}"
            if result.requests_per_second < 100
            else f"{result.requests_per_second:.0f}",
            f"{result.p50_ms:.1f}",
            f"{result.p95_ms:.1f}",
            f"{result.p99_ms:.1f}",
            ", ".join(f"{name} {load.mean_batch:.1f}" for name, load in stages),
            f"{sum(load.busy for _, load in stages):.0%}",
            "-" if result.server_cpu_cores is None else f"{result.server_cpu_cores:.1f}",
            ", ".join(f"{count} x {status}" for status, count in result.errors.items()) or "0",
        )
    return table


def _split_param(value: str) -> tuple[str, str]:
    """Read ``name=value``.

    Parameters
    ----------
    value : str
        Value of ``--param``.

    Returns
    -------
    tuple[str, str]
        Name and value.

    Raises
    ------
    ValueError
        If there is no ``=``.
    """
    name, separator, text = value.partition("=")
    if not separator:
        raise ValueError(f"--param {value}: expected name=value.")
    return name, text


def _authenticator(api_key: str | None, api_keys_file: Path | None) -> Authenticator | None:
    """Choose how requests are authenticated.

    Parameters
    ----------
    api_key : str | None
        Value of ``--api-key``.
    api_keys_file : Path | None
        Value of ``--api-keys-file``.

    Returns
    -------
    Authenticator | None
        ``None`` if neither is set: the API is open.

    Raises
    ------
    ValueError
        If both are set or the key is empty.
    """
    if api_keys_file is not None:
        if api_key is not None:
            # Otherwise a forgotten ANYBATCH_API_KEY would keep working after
            # its owner is removed from the file.
            raise ValueError(
                "--api-key (ANYBATCH_API_KEY) and --api-keys-file exclude each other; move the key into the file."
            )
        return KeyFile(api_keys_file)
    if api_key is None:
        return None
    if not api_key:
        raise ValueError("--api-key is empty; give a key, or leave the option out for an open API.")
    return SharedKey(api_key)


def _batch_configs(model: Model[object], sizes: list[str], waits: list[str]) -> dict[str, BatchConfig]:
    """Combine the limits from the command line with those of the model.

    Parameters
    ----------
    model : Model[object]
        Model whose stages to configure.
    sizes : list[str]
        Values of ``--max-batch-size``.
    waits : list[str]
        Values of ``--max-wait-ms``.

    Returns
    -------
    dict[str, BatchConfig]
        Limits of every stage.

    Raises
    ------
    ModelLoadError
        If a value is malformed or names a stage the model does not have.
    """
    stages = model.stages()
    size_by_stage = {name: float(stage.config.max_batch_size) for name, stage in stages.items()}
    wait_by_stage = {name: stage.config.max_wait_ms for name, stage in stages.items()}
    for option, values, limits in (
        ("--max-batch-size", sizes, size_by_stage),
        ("--max-wait-ms", waits, wait_by_stage),
    ):
        # General values first, so that their order on the command line does not matter.
        for value in sorted(values, key=lambda text: "=" in text):
            stage, _, number = value.rpartition("=")
            if stage and stage not in stages:
                raise ModelLoadError(f"{option} {value}: the model has stages {', '.join(stages)}.")
            try:
                limit = float(int(number)) if option == "--max-batch-size" else float(number)
            except ValueError as exc:
                raise ModelLoadError(f"{option} {value}: expected a number or STAGE=number.") from exc
            limits.update(dict.fromkeys([stage] if stage else stages, limit))
    return {name: BatchConfig(int(size_by_stage[name]), wait_by_stage[name]) for name in stages}


if __name__ == "__main__":
    app(prog_name="anybatch")
