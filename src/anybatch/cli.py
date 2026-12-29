"""Command line: ``anybatch serve <model>``, ``run <model>``, ``bench <files>``, and ``tune <model> <files>``."""

import asyncio
import json
import os
import shlex
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Annotated

import PIL.Image
import structlog
import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from anybatch.banner import print_banner
from anybatch.bench import LevelResult, Payload, file_payload, find_endpoint, json_payload, run_level
from anybatch.config import ConfigError, EngineMode, batch_configs, load_settings
from anybatch.engine import Engine
from anybatch.errors import AnyBatchError
from anybatch.loading import choose_preset, create_model, parse_options, resolve_model
from anybatch.server.logs import LogFormat, LogLevel, configure_logging
from anybatch.serving import prepare_server
from anybatch.switches import CHOICES, SWITCHES, Switch, choose_switches
from anybatch.tune import MIN_GAIN, Advice, Trial, Tuning, Variant, has_nvidia_gpu, measure_server, tune

_logger = structlog.get_logger("anybatch.server")

# Fewer inputs than this rarely show that an option changes answers.
_FEW_INPUTS = 20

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
            help="Preset (yolo, easyocr, paddleocr, timm, embeddings, rerank, transformers, speech, sklearn, onnx), file or folder with weights, which chooses the preset itself (best.pt, model.joblib, ./my-bert), or file.py:Class."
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
    prepare_ahead: Annotated[
        bool | None,
        typer.Option(
            help="Prepare the next batch while the GPU computes the current one. Default: on for yolo and timm."
        ),
    ] = None,
    jobs_dir: Annotated[
        Path | None, typer.Option(help="Accept background jobs and keep them in this directory.")
    ] = None,
    jobs_redis_url: Annotated[
        str | None, typer.Option(help="Instead of --jobs-dir: share the jobs with other servers in this Redis.")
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
    log_format: Annotated[
        LogFormat, typer.Option(help="console for people, json for log collectors.")
    ] = LogFormat.CONSOLE,
    access_log_sample: Annotated[float, typer.Option(min=0, max=1, help="Share of successful requests to log.")] = 0.01,
    slow_request_ms: Annotated[float, typer.Option(min=0, help="Always log requests this slow.")] = 1000,
    docs: Annotated[
        bool, typer.Option(help="Serve /docs, /redoc, and /openapi.json. --no-docs also turns off /playground.")
    ] = True,
    playground: Annotated[bool, typer.Option(help="Serve a page for trying the model at /playground.")] = True,
    playground_examples: Annotated[
        Path | None, typer.Option(help="Directory with inputs to offer on that page; readable without a key.")
    ] = None,
    otlp_traces_endpoint: Annotated[
        str | None, typer.Option(help="Send traces to this OpenTelemetry URL: http://localhost:4318/v1/traces.")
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
        if target.preset is not None:
            _logger.info("preset_chosen", preset=target.preset, reason=target.reason)
        run_server = prepare_server(target.factory, settings, name=target.name, implied=target.options)
    except (AnyBatchError, OSError, TypeError, ValueError) as exc:
        if log_level is LogLevel.DEBUG:
            raise
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    run_server()


@app.command("run", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def run_model(
    model: Annotated[str, typer.Argument(help="What to run, as for `anybatch serve`.")],
    arguments: Annotated[
        list[str] | None,
        typer.Argument(
            metavar="[FILES]... [OPTIONS OF THE MODEL]...",
            help="Files, folders, or patterns to run, then options for the model.",
        ),
    ] = None,
    text: Annotated[
        list[str] | None, typer.Option("--input", help="JSON or text to run instead of files; repeatable.")
    ] = None,
    param: Annotated[list[str] | None, typer.Option(help="Model parameter, name=value; repeatable.")] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Save the results: .jsonl, .txt, .jpg or .png with boxes drawn, or a folder."
        ),
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print one line of JSON per input.")] = False,
) -> None:
    """Try a model in the terminal, without a server.

    With files or --input, prints the results and exits. Without them, opens
    a console: type a path or a text, and /help for the commands.
    """  # noqa: DOC101, DOC103
    # Only this command needs the console; the server should start fast.
    from anybatch.console.files import ResultWriter
    from anybatch.console.screen import LogStream, Screen
    from anybatch.console.session import Session
    from anybatch.console.shell import Shell, read_pairs

    files, options = _split_arguments(arguments or [])
    configure_logging(LogLevel.WARNING, LogFormat.CONSOLE, LogStream())
    screen = Screen()
    try:
        # The same variables as for the server: ANYBATCH_MODEL_WEIGHTS and others.
        settings = load_settings({}, os.environ, {"model": model}, parse_options(options))
        target = resolve_model(model)
        instance = create_model(target.factory, settings.model_options(target.options))
        # Nobody else waits, so a slow model may take its time.
        engine = Engine(
            instance,
            batch_configs=batch_configs(instance, settings.sources),
            timeout_seconds=86400,
            prepare_ahead=settings.server.prepare_ahead,
        )
        session = Session(engine, target.name)
        session.set(read_pairs(param or []))
        items = [item for value in text or [] for item in session.reader.read_line(value)]
        items += session.reader.read_paths(files) if files else []
        if not items and (output is not None or as_json):
            raise ValueError("--output and --json need files or --input; in the console, use /save and /json.")
        if output is not None:
            # Complain about a wrong path before the model loads.
            _ = ResultWriter(session, output, items)
        if not items and sys.stdin.isatty():
            print_banner(screen.status)
        with asyncio.Runner() as runner:
            with screen.loading(target.name):
                runner.run(engine.start())
            try:
                if items:
                    summary = runner.run(screen.run(session, items, save_to=output, as_json=as_json))
                    has_failed = summary.failed > 0
                else:
                    shell = Shell(session, screen, runner)
                    if sys.stdin.isatty():
                        shell.run_terminal()
                    else:
                        shell.run_lines(sys.stdin)
                    has_failed = shell.has_failed and not sys.stdin.isatty()
            finally:
                runner.run(engine.stop())
    except KeyboardInterrupt as exc:
        typer.echo("Stopped.", err=True)
        raise typer.Exit(130) from exc
    except (AnyBatchError, OSError, TypeError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(2) from exc
    if has_failed:
        raise typer.Exit(1)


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
        payloads = _payloads(files or [], text or [], param or [])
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


@app.command("tune", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def tune_server(
    model: Annotated[str, typer.Argument(help="What to serve, as for `anybatch serve`.")],
    arguments: Annotated[
        list[str] | None,
        typer.Argument(metavar="[FILES]... [OPTIONS OF SERVE]...", help="Files to send, then options for the server."),
    ] = None,
    text: Annotated[
        list[str] | None, typer.Option("--input", help="JSON or text to send instead of files; repeatable.")
    ] = None,
    param: Annotated[list[str] | None, typer.Option(help="Model parameter, name=value; repeatable.")] = None,
    clients: Annotated[int, typer.Option(min=1, help="Clients that send at the same time.")] = 32,
    seconds: Annotated[float, typer.Option(min=0.1, help="Duration of each measurement.")] = 3.0,
    api_key: Annotated[str | None, typer.Option(envvar="ANYBATCH_API_KEY", help="Key of the server.")] = None,
) -> None:
    """Find the fastest options for a model on this machine.

    Starts the model many times, each time with one more change: options of
    the preset such as `--half`, the engine in a process of its own, several
    API servers, larger batches. Says about each option what it brings and
    whether it changes the answers, and prints the command to use. Nothing
    else should run meanwhile. Options you give stay as they are.

    Use inputs and a number of clients like those you expect: a different
    load has a different best answer.
    """  # noqa: DOC101, DOC103
    names, options = _split_arguments(arguments or [])
    files = [Path(name) for name in names]

    def measure(variant: Variant) -> Trial:
        """Measure a variant and say how it went.

        Parameters
        ----------
        variant : Variant
            Options to try.

        Returns
        -------
        Trial
            The measurements.
        """
        typer.echo(f"{shlex.join(variant.options) or 'defaults'} ... ", err=True, nl=False)
        arguments = [model, *options]
        trial = measure_server(arguments, variant, payloads, clients=clients, seconds=seconds, api_key=api_key)
        typer.echo("failed" if trial.loaded is None else f"{_rate(trial.speed)} req/s", err=True)
        return trial

    try:
        payloads = _payloads(files, text or [], param or [])
        chosen = choose_preset(model)
        preset = None if chosen is None else chosen.preset
        given = _given_settings(options)
        switches, skipped = _switches(preset, given, files)
        # Each API server needs a core to be of use, and the engine one more.
        cores = 0 if sys.platform == "win32" else max(1, (os.cpu_count() or 1) - 1)
        if fixed := given.keys() & {"engine", "api_server_count"}:
            cores = 0
            skipped |= {f"--{name.replace('_', '-')}": "set by you" for name in sorted(fixed)}
        tuning = tune(measure, max_api_servers=cores, switches=switches)
    except (AnyBatchError, OSError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc
    console = Console()
    console.print(trials_table(tuning.trials, clients))
    console.print(advice_table(tuning.advice, skipped, CHOICES.get(preset or "", {})))
    if abs(tuning.drift) >= MIN_GAIN:
        typer.echo(
            f"Do not rely on this: the defaults ran {tuning.drift:+.0%} in the end compared with the start, "
            + "so something else uses this machine. Stop it and run again.\n"
        )
    _print_commands(tuning, ["anybatch", "serve", model, *options], clients)
    if any(trial.is_generator_busy for trial in tuning.trials):
        typer.echo("The load generator used a whole CPU core, so the fastest servers may be faster than shown.")


def _given_settings(options: Sequence[str]) -> dict[str, object]:
    """Collect what the operator has set for the server and the model.

    Parameters
    ----------
    options : Sequence[str]
        Options of ``anybatch serve`` from the command line.

    Returns
    -------
    dict[str, object]
        Values by name, also those from variables and from the file of
        ``--config``.
    """
    given = parse_options(options)
    config = {"config": given["config"]} if "config" in given else {}
    sources = load_settings({}, os.environ, config).sources
    settings = {name: item.value for source in sources for name, item in {**source.settings, **source.options}.items()}
    return settings | given


def _switches(
    preset: str | None, given: Mapping[str, object], files: Sequence[Path]
) -> tuple[list[Switch], dict[str, str]]:
    """Find the options of the model that are worth trying here.

    Parameters
    ----------
    preset : str | None
        Name of the preset; ``None`` for a model class.
    given : Mapping[str, object]
        What the operator has set, by name.
    files : Sequence[Path]
        Files to send.

    Returns
    -------
    tuple[list[Switch], dict[str, str]]
        Options to try, and why the others are not tried.
    """
    # Looking for a GPU imports PyTorch, which takes seconds.
    needs_gpu = any(switch.needs_gpu for switch in SWITCHES.get(preset or "", ()))
    has_gpu = needs_gpu and has_nvidia_gpu(str(given.get("device", "auto")))
    return choose_switches(preset, given, has_gpu=has_gpu, photo_side=max(map(_photo_side, files), default=0))


def _photo_side(path: Path) -> int:
    """Read the size of a JPEG file.

    Parameters
    ----------
    path : Path
        Any file.

    Returns
    -------
    int
        Longer side in pixels; 0 if it is something else.
    """
    try:
        with PIL.Image.open(path) as image:
            return max(image.size) if image.format in ("JPEG", "MPO") else 0
    except OSError:
        return 0


def _print_commands(tuning: Tuning, command: Sequence[str], clients: int) -> None:
    """Print how to serve the model.

    Parameters
    ----------
    tuning : Tuning
        Result of the search.
    command : Sequence[str]
        Command with the defaults.
    clients : int
        Number of clients.
    """
    defaults, careful, fastest = tuning.trials[0], tuning.careful, tuning.fastest
    if careful is defaults:
        what = "nothing else" if fastest is careful else "nothing that keeps the answers"
        typer.echo(f"The defaults are the best here: {what} was at least {MIN_GAIN:.0%} faster.")
    else:
        kind = "The fastest" if fastest is careful else "The fastest without options that may change answers"
        same, compared = defaults.same_answers(careful)
        typer.echo(
            f"{kind}, {_gain(careful, defaults)} requests per second with {clients} clients, "
            + f"with the same answers for {same} of {compared} inputs:"
        )
    typer.echo(f"\n  {shlex.join([*command, *careful.variant.options])}\n")
    if fastest is not careful:
        same, compared = defaults.same_answers(fastest)
        typer.echo(
            f"The fastest of all, {_gain(fastest, defaults)}, with the same answers for {same} of {compared} inputs:"
        )
        typer.echo(f"\n  {shlex.join([*command, *fastest.variant.options])}\n")
        if compared < _FEW_INPUTS:
            typer.echo(f"{compared} inputs say little about the answers; give at least {_FEW_INPUTS} to rely on it.")


def _gain(trial: Trial, defaults: Trial) -> str:
    """Write how much faster a server is.

    Parameters
    ----------
    trial : Trial
        The server.
    defaults : Trial
        The one to compare with.

    Returns
    -------
    str
        For example ``"+52%"``.
    """
    return f"{trial.speed / defaults.speed - 1:+.0%}"


def _rate(speed: float) -> str:
    """Write requests per second with three digits or more.

    Parameters
    ----------
    speed : float
        Requests per second.

    Returns
    -------
    str
        For example ``"8.25"`` or ``"1244"``.
    """
    return f"{speed:.3g}" if speed < 100 else f"{speed:.0f}"


def _split_arguments(arguments: list[str]) -> tuple[list[str], list[str]]:
    """Separate files from the options that follow them.

    Parameters
    ----------
    arguments : list[str]
        Arguments that the command itself does not know.

    Returns
    -------
    tuple[list[str], list[str]]
        Files, and everything from the first option on.
    """
    count = next((index for index, value in enumerate(arguments) if value.startswith("--")), len(arguments))
    return arguments[:count], arguments[count:]


def _payloads(files: Sequence[Path], texts: Sequence[str], params: Sequence[str]) -> list[Payload]:
    """Build the requests that the command line describes.

    Parameters
    ----------
    files : Sequence[Path]
        Files to upload.
    texts : Sequence[str]
        Values of ``--input``.
    params : Sequence[str]
        Values of ``--param``.

    Returns
    -------
    list[Payload]
        One request for each file and text.

    Raises
    ------
    ValueError
        If there is nothing to send or a parameter is malformed.
    """  # noqa: DOC502  (a malformed parameter is found by the helper)
    by_name = dict(_split_param(value) for value in params)
    payloads = [file_payload(path, by_name) for path in files]
    payloads += [json_payload(value, by_name) for value in texts]
    if not payloads:
        raise ValueError("Nothing to send; give files, or --input for models that take text or numbers.")
    return payloads


def trials_table(trials: Sequence[Trial], clients: int) -> Table:
    """Lay out what was tried for the terminal.

    Parameters
    ----------
    trials : Sequence[Trial]
        One row each; the first is the one to compare with.
    clients : int
        Number of clients.

    Returns
    -------
    Table
        The table.
    """
    table = Table(title=f"{clients} clients")
    # Folded in a narrow terminal, not cut: the options are there to be copied.
    table.add_column("options", overflow="fold")
    for heading in ("req/s", "gain", "p95 ms", "mean batch", "alone, p50 ms", "same"):
        table.add_column(heading, justify="right")
    for trial in trials:
        name = " ".join(trial.variant.options) or "defaults"
        if trial.loaded is None or trial.alone is None:
            table.add_row(name, "failed")
            typer.echo(f"{name}: {trial.problem}", err=True)
            continue
        table.add_row(
            name,
            _rate(trial.speed),
            _gain(trial, trials[0]),
            f"{trial.loaded.p95_ms:.1f}",
            ", ".join(f"{stage} {load.mean_batch:.1f}" for stage, load in trial.loaded.stages.items()),
            f"{trial.alone.p50_ms:.1f}",
            "{} of {}".format(*trials[0].same_answers(trial)),
        )
    return table


def advice_table(advice: Sequence[Advice], skipped: Mapping[str, str], choices: Mapping[str, str]) -> Table:
    """Lay out what to do with each option for the terminal.

    Parameters
    ----------
    advice : Sequence[Advice]
        Options that were tried.
    skipped : Mapping[str, str]
        Options that were not, and why.
    choices : Mapping[str, str]
        Options of the preset that trade quality for speed, and how.

    Returns
    -------
    Table
        The table.
    """
    table = Table(title="What each option brings")
    table.add_column("option")
    for heading in ("gain", "same answers"):
        table.add_column(heading, justify="right")
    table.add_column("advice")
    for item in advice:
        gain = "" if item.gain is None else f"{item.gain:+.0%}"
        same = "" if item.same is None else "{} of {}".format(*item.same)
        style = "green" if item.is_wanted else None
        # Text, because "[transformers]" would be taken for markup.
        table.add_row(item.option, gain, same, Text(item.verdict), style=style)
    for option, reason in skipped.items():
        table.add_row(option, "", "", Text(f"not tried: {reason}"), style="dim")
    for option, hint in {**choices, "--max-wait-ms": "longer fills batches, shorter answers sooner"}.items():
        table.add_row(option, "", "", Text(f"your choice: {hint}"), style="dim")
    return table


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
        typer.echo(f"{level} clients: warm-up, then {seconds:g} s ...", err=True)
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
