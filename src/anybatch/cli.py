"""Command line: ``anybatch serve <model>`` and ``anybatch bench <files>``."""

import asyncio
import json
import os
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from anybatch.bench import LevelResult, Payload, file_payload, find_endpoint, json_payload, run_level
from anybatch.config import ConfigError, EngineMode, load_settings
from anybatch.errors import AnyBatchError
from anybatch.loading import parse_options, resolve_model
from anybatch.server.logs import LogFormat, LogLevel, configure_logging
from anybatch.serving import prepare_server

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
        str | None,
        typer.Argument(
            help="Preset (yolo, easyocr, paddleocr, timm, embeddings, transformers, sklearn, onnx), file (yolo11n.pt, model.onnx), or file.py:Class."
        ),
    ] = None,
    config: Annotated[Path | None, typer.Option(help="YAML file with these settings.")] = None,
    host: Annotated[str, typer.Option(help="Address to listen on; 0.0.0.0 for all.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to listen on.")] = 8000,
    engine: Annotated[
        EngineMode | None,
        typer.Option(help="process: batches and the model in a process of their own. Default: thread."),
    ] = None,
    api_server_count: Annotated[
        int, typer.Option(min=1, help="Processes for HTTP, for one model. More than one implies --engine process.")
    ] = 1,
    served_model_name: Annotated[str | None, typer.Option(help="Name in the API. Default: from the model.")] = None,
    api_key: Annotated[str | None, typer.Option(help="Require this key for /v1.")] = None,
    api_keys_file: Annotated[
        Path | None,
        typer.Option(
            help="Instead of --api-key: a key for each client, one 'name: key' per line. Edits apply at once."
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
    playground_examples: Annotated[
        Path | None, typer.Option(help="Directory with inputs to offer on that page; readable without a key.")
    ] = None,
) -> None:
    """Serve one model over HTTP.

    Options that are not listed here go to the model: `--weights best.pt`
    becomes the `weights` argument of the model.

    Everything can also be set by variables, `ANYBATCH_MAX_PENDING` for
    `--max-pending` and `ANYBATCH_MODEL_WEIGHTS` for `--weights`, or in the
    file of `--config`. Options win over variables, variables over the file.
    """  # noqa: DOC101, DOC103
    # The rules are off because Typer prints the docstring as the command's
    # help, and each option already documents itself.
    # By name, because new versions of Typer carry their own copy of Click.
    given: dict[str, object] = {}
    for name, value in context.params.items():
        source = context.get_parameter_source(name)
        if source is not None and source.name == "COMMANDLINE":
            given[name] = value
    extra = list(context.args)
    if model is not None and model.startswith("--"):
        # Without a model, the first option of the model lands in its place.
        del given["model"]
        extra.insert(0, model)
    try:
        settings = load_settings({}, os.environ, given, parse_options(extra))
        if settings.server.model is None:
            raise ConfigError("Name a model: anybatch serve yolo11n.pt, ANYBATCH_MODEL, or model in the config.")
        target = resolve_model(settings.server.model)
        configure_logging(settings.server.log_level, settings.server.log_format)
        run_server = prepare_server(target.factory, settings, name=target.name, implied=target.options)
    except (AnyBatchError, OSError, TypeError, ValueError) as exc:
        if log_level is LogLevel.DEBUG:
            raise
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    run_server()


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


if __name__ == "__main__":
    app(prog_name="anybatch")
