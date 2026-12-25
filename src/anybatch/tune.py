"""Find the options that serve one model fastest on this machine.

What is best depends on the model, the CPU, the GPU, and the requests, so it
is measured. Each step starts from the best server so far and tries a change::

    defaults ──> own process for the engine ──> 2, 3, ... API servers ──> larger batches

A change is kept if it answers at least :data:`MIN_GAIN` more requests. Smaller
differences are noise, and then the simpler server is the better one.
"""

import asyncio
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from anybatch.bench import BenchError, LevelResult, Payload, find_endpoint, run_level

MIN_GAIN = 0.10
"""Least gain in requests per second that counts; repeated runs differ by several percent."""

_ROUNDS = 3
_FULL_BATCH = 0.7
# A running server may use the same storage for its jobs, and nobody wants
# the traces of a load test among those of clients.
_NOT_FOR_TRIALS = ("ANYBATCH_JOBS_DIR", "ANYBATCH_JOBS_REDIS_URL", "ANYBATCH_OTLP_TRACES_ENDPOINT")
# Above this share of a core the load generator is what is being measured.
_GENERATOR_BUSY = 0.9


@dataclass(frozen=True, slots=True)
class Variant:
    """Options of ``anybatch serve`` to try.

    Attributes
    ----------
    has_own_process : bool
        Whether to give the engine a process of its own.
    api_servers : int
        Number of API servers.
    batch_sizes : Mapping[str, int]
        Limits to change, by stage.
    """

    has_own_process: bool = False
    api_servers: int = 1
    batch_sizes: Mapping[str, int] = field(default_factory=dict)

    @property
    def options(self) -> list[str]:
        """The options as written on the command line; empty for the defaults."""
        options: list[str] = []
        if self.api_servers > 1:
            options += ["--api-server-count", str(self.api_servers)]
        elif self.has_own_process:
            options += ["--engine", "process"]
        for stage, size in self.batch_sizes.items():
            options += ["--max-batch-size", f"{stage}={size}"]
        return options


@dataclass(frozen=True, slots=True)
class Trial:
    """What a variant achieved.

    Attributes
    ----------
    variant : Variant
        The options.
    alone : LevelResult | None
        Measurement with a single client; ``None`` if the server failed.
    loaded : LevelResult | None
        Median measurement with all clients; ``None`` if the server failed.
    batch_limits : Mapping[str, int]
        Limits in effect by stage.
    is_generator_busy : bool
        Whether the load generator had no CPU time left, so that the server
        may be faster than measured.
    problem : str | None
        Why the server failed, e.g. because the batches do not fit in memory.
    """

    variant: Variant
    alone: LevelResult | None = None
    loaded: LevelResult | None = None
    batch_limits: Mapping[str, int] = field(default_factory=dict)
    is_generator_busy: bool = False
    problem: str | None = None

    @property
    def speed(self) -> float:
        """Requests per second with all clients; 0 if the server failed."""
        return 0.0 if self.loaded is None else self.loaded.requests_per_second


def tune(measure: Callable[[Variant], Trial], *, max_api_servers: int) -> tuple[Trial, list[Trial]]:
    """Look for the fastest variant.

    Parameters
    ----------
    measure : Callable[[Variant], Trial]
        Runs a server and measures it.
    max_api_servers : int
        Most API servers to try; 0 to keep everything in one process.

    Returns
    -------
    tuple[Trial, list[Trial]]
        The best one, and all in the order they ran. The first one has the
        defaults.

    Raises
    ------
    BenchError
        If the server does not work with its defaults.
    """
    best = measure(Variant())
    if best.problem is not None:
        raise BenchError(best.problem)
    trials = [best]

    def is_better(variant: Variant) -> bool:
        """Measure a variant and keep it if it is worth it.

        Parameters
        ----------
        variant : Variant
            Options to try.

        Returns
        -------
        bool
            Whether it is the best one now.
        """
        nonlocal best
        trial = measure(variant)
        trials.append(trial)
        if trial.speed < best.speed * (1 + MIN_GAIN):
            return False
        best = trial
        return True

    if max_api_servers >= 1:
        _ = is_better(Variant(has_own_process=True))
    for count in range(2, max_api_servers + 1):
        if not is_better(replace(best.variant, has_own_process=True, api_servers=count)):
            break
    while larger := _larger_batches(best):
        if not is_better(replace(best.variant, batch_sizes={**best.variant.batch_sizes, **larger})):
            break
    return best, trials


def _larger_batches(trial: Trial) -> dict[str, int]:
    """Double the limits that were reached.

    Parameters
    ----------
    trial : Trial
        Measurement with the current limits.

    Returns
    -------
    dict[str, int]
        New limits by stage; empty if the clients fill no batch, so that a
        larger limit would change nothing.
    """
    if trial.loaded is None:
        return {}
    return {
        stage: 2 * trial.batch_limits[stage]
        for stage, load in trial.loaded.stages.items()
        if stage in trial.batch_limits and load.mean_batch >= _FULL_BATCH * trial.batch_limits[stage]
    }


def measure_server(
    arguments: Sequence[str],
    variant: Variant,
    payloads: Sequence[Payload],
    *,
    clients: int,
    seconds: float,
    api_key: str | None = None,
) -> Trial:
    """Start a server, load it, and stop it.

    Parameters
    ----------
    arguments : Sequence[str]
        Arguments of ``anybatch serve``: the model and its options.
    variant : Variant
        Options to add.
    payloads : Sequence[Payload]
        Requests to send in turn.
    clients : int
        Number of clients.
    seconds : float
        Duration of a measurement. There is one with a single client and
        three with all of them, of which the median counts.
    api_key : str | None
        Key to send, if the server needs one.

    Returns
    -------
    Trial
        The measurements, or the problem.
    """
    try:
        with _running([*arguments, *variant.options], api_key) as (url, limits):
            _, path = asyncio.run(find_endpoint(url, api_key))

            def level(concurrency: int) -> LevelResult:
                """Measure one number of clients.

                Parameters
                ----------
                concurrency : int
                    Number of clients.

                Returns
                -------
                LevelResult
                    The measurements.
                """
                return asyncio.run(
                    run_level(url, path, payloads, concurrency=concurrency, seconds=seconds, api_key=api_key)
                )

            alone = level(1)
            wall, cpu = time.perf_counter(), time.process_time()
            # New connections each time: which requests meet in a batch settles
            # into a pattern, and one pattern can be 1.5 times faster than
            # another on the same server.
            rounds = sorted((level(clients) for _ in range(_ROUNDS)), key=lambda result: result.requests_per_second)
            loaded = rounds[_ROUNDS // 2]
            share = (time.process_time() - cpu) / (time.perf_counter() - wall)
    except BenchError as exc:
        return Trial(variant, problem=str(exc))
    return Trial(variant, alone, loaded, limits, is_generator_busy=share >= _GENERATOR_BUSY)


@contextmanager
def _running(arguments: Sequence[str], api_key: str | None) -> Generator[tuple[str, dict[str, int]], None, None]:
    """Run a server on a free port of this machine.

    Parameters
    ----------
    arguments : Sequence[str]
        Arguments of ``anybatch serve``.
    api_key : str | None
        Key to ask with whether it is ready.

    Yields
    ------
    tuple[str, dict[str, int]]
        Address, and the largest batch of each stage.

    Raises
    ------
    BenchError
        If the server ends before it is ready; has the end of its output.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    url = f"http://127.0.0.1:{port}"
    # Last, because the last value of an option counts.
    own = ["--host", "127.0.0.1", "--port", str(port), "--log-format", "json", "--log-level", "info"]
    command = [sys.executable, "-P", "-m", "anybatch.cli", "serve", *arguments, *own]
    environment = {name: value for name, value in os.environ.items() if name not in _NOT_FOR_TRIALS}
    with (
        tempfile.TemporaryDirectory() as directory,
        (Path(directory) / "log").open("w+") as log,
        subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment) as process,
    ):
        try:
            while not _is_ready(url, api_key):
                if process.poll() is not None:
                    raise BenchError(f"The server did not start: {Path(log.name).read_text()[-2000:].strip()}")
                time.sleep(0.1)
            yield url, _batch_limits(Path(log.name).read_text())
        finally:
            process.terminate()


def _is_ready(url: str, api_key: str | None) -> bool:
    """Tell whether a server accepts requests.

    Parameters
    ----------
    url : str
        Its address.
    api_key : str | None
        Key to send.

    Returns
    -------
    bool
        ``False`` while nothing listens there.

    Raises
    ------
    BenchError
        If it answers but refuses, for example because of the key.
    """
    try:
        _ = asyncio.run(find_endpoint(url, api_key))
    except BenchError as exc:
        if exc.__cause__ is None:
            raise
        return False
    return True


def _batch_limits(log: str) -> dict[str, int]:
    """Read the limits of the stages from the log of a server.

    Parameters
    ----------
    log : str
        JSON lines; libraries may have printed others.

    Returns
    -------
    dict[str, int]
        Largest batch by stage.
    """
    for line in log.splitlines():
        if '"model_loaded"' in line:
            return json.loads(line)["max_batch_size"]
    return {}
