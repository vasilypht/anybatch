"""Find the options that serve one model fastest on this machine.

What is best depends on the model, the CPU, the GPU, and the requests, so it
is measured. Trying every combination would take an hour, so each step starts
from the best server so far and tries one change::

    defaults ──> options that keep the answers ──> own process for the engine
             ──> 2, 3, ... API servers ──> larger batches ══> fastest with the same answers

    from there ──> options that may change answers, and again those without a
                   gain so far ──> process, API servers, batches
               ──> each option left out once ══> fastest of all

A change is kept if it answers at least :data:`MIN_GAIN` more requests. Smaller
differences are noise, and then the simpler server is the better one. An
option without a gain gets a second chance, because it may only help once
something else is no longer the limit. Leaving out each option at the end shows
what it brings together with the others, and drops those that later ones made
useless. Then the defaults run again, to notice a machine that became faster or
slower meanwhile. A pair of options that helps only together is missed.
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

from anybatch.agreement import count_same
from anybatch.bench import BenchError, LevelResult, Payload, fetch_answers, find_endpoint, run_level
from anybatch.switches import Switch

MIN_GAIN = 0.10
"""Least gain in requests per second that counts; repeated runs differ by several percent."""

_ROUNDS = 3
_FULL_BATCH = 0.7
# An option is dropped at the end if the server is at most this much slower without it.
_MOST_LOSS = MIN_GAIN / 2
# Which requests share a batch changes about one answer of YOLO in 128, also
# without any option, so a single difference proves nothing about an option.
_MOST_CHANCE = 0.02
# More would take long with slow models and say little more.
_MOST_COMPARED = 200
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
    switches : tuple[str, ...]
        Options of the model to add, such as ``"--half"``.
    """

    has_own_process: bool = False
    api_servers: int = 1
    batch_sizes: Mapping[str, int] = field(default_factory=dict)
    switches: tuple[str, ...] = ()

    @property
    def options(self) -> list[str]:
        """The options as written on the command line; empty for the defaults."""
        options = list(self.switches)
        if self.api_servers > 1:
            options += ["--api-server-count", str(self.api_servers)]
        elif self.has_own_process:
            options += ["--engine", "process"]
        for stage, size in self.batch_sizes.items():
            options += ["--max-batch-size", f"{stage}={size}"]
        return options

    @property
    def parts(self) -> dict[str, str]:
        """What differs from the defaults: values by option, empty for options without one."""
        parts = dict.fromkeys(self.switches, "")
        if self.api_servers > 1:
            parts["--api-server-count"] = str(self.api_servers)
        elif self.has_own_process:
            parts["--engine"] = "process"
        if self.batch_sizes:
            parts["--max-batch-size"] = ", ".join(f"{stage}={size}" for stage, size in self.batch_sizes.items())
        return parts

    def without(self, option: str) -> "Variant":
        """Leave out one of the :attr:`parts`.

        Parameters
        ----------
        option : str
            Its key.

        Returns
        -------
        Variant
            The rest.
        """
        if option in ("--api-server-count", "--engine"):
            return replace(self, has_own_process=False, api_servers=1)
        if option == "--max-batch-size":
            return replace(self, batch_sizes={})
        return replace(self, switches=tuple(name for name in self.switches if name != option))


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
    answers : Sequence[object | None]
        What the model said to the first inputs, to compare with another
        trial; empty if the server failed.
    problem : str | None
        Why the server failed, e.g. because the batches do not fit in memory.
    """

    variant: Variant
    alone: LevelResult | None = None
    loaded: LevelResult | None = None
    batch_limits: Mapping[str, int] = field(default_factory=dict)
    is_generator_busy: bool = False
    answers: Sequence[object | None] = ()
    problem: str | None = None

    @property
    def speed(self) -> float:
        """Requests per second with all clients; 0 if the server failed."""
        return 0.0 if self.loaded is None else self.loaded.requests_per_second

    def same_answers(self, other: "Trial") -> tuple[int, int]:
        """Compare the answers of another trial with these.

        Parameters
        ----------
        other : Trial
            Trial with the same inputs.

        Returns
        -------
        tuple[int, int]
            Inputs with the same answer, and inputs compared; zeros if one of
            the servers failed.
        """
        if self.loaded is None or other.loaded is None:
            return 0, 0
        return count_same(self.answers, other.answers)


@dataclass(frozen=True, slots=True)
class Advice:
    """What to do with one option.

    Attributes
    ----------
    option : str
        The option, with its value if it has one.
    verdict : str
        The advice, and why.
    gain : float | None
        Requests per second with the option compared to the same server
        without it, 0.1 for 10% more; ``None`` if it was not measured.
    same : tuple[int, int] | None
        Inputs with the same answer with and without it, and inputs compared.
    is_wanted : bool
        Whether to turn it on.
    """

    option: str
    verdict: str
    gain: float | None = None
    same: tuple[int, int] | None = None
    is_wanted: bool = False


@dataclass(frozen=True, slots=True)
class Tuning:
    """Result of a search.

    Attributes
    ----------
    trials : Sequence[Trial]
        All servers in the order they ran. The first one has the defaults.
    careful : Trial
        The fastest server without options that may change answers.
    fastest : Trial
        The fastest one of all; the same object if no such option helps.
    advice : Sequence[Advice]
        What was found out about each option, the useful ones first.
    drift : float
        How much faster the server with the defaults was at the end than at
        the start, 0.1 for 10%. Far from 0, something else was using the
        machine and the results cannot be trusted.
    """

    trials: Sequence[Trial]
    careful: Trial
    fastest: Trial
    advice: Sequence[Advice]
    drift: float = 0.0


def tune(measure: Callable[[Variant], Trial], *, max_api_servers: int, switches: Sequence[Switch] = ()) -> Tuning:
    """Look for the fastest variant.

    Parameters
    ----------
    measure : Callable[[Variant], Trial]
        Runs a server and measures it.
    max_api_servers : int
        Most API servers to try; 0 to keep everything in one process.
    switches : Sequence[Switch]
        Options of the model to try.

    Returns
    -------
    Tuning
        The best variants and what each option brought.

    Raises
    ------
    BenchError
        If the server does not work with its defaults.
    """
    defaults = measure(Variant())
    if defaults.problem is not None:
        raise BenchError(defaults.problem)
    search = _Search(measure, defaults, max_api_servers)
    safe = [switch for switch in switches if not switch.changes_answers]
    risky = [switch for switch in switches if switch.changes_answers]
    careful = search.climb(defaults, safe, keep_answers=True)
    fastest = careful
    if risky or search.differing:
        fastest = search.climb(careful, [*risky, *safe], keep_answers=False)
    fastest = search.prune(fastest)
    if not {switch.option for switch in risky}.union(search.differing).intersection(fastest.variant.switches):
        careful = fastest
    drift = 0.0
    if fastest is not defaults:
        # All gains rest on the first measurement, minutes ago.
        drift = measure(defaults.variant).speed / defaults.speed - 1
    return Tuning(search.trials, careful, fastest, search.advise(careful, fastest, switches), drift)


@dataclass(frozen=True, slots=True)
class _Step:
    """One change that was tried.

    Attributes
    ----------
    before : Trial
        The server without the change.
    after : Trial
        The server with it.
    value : str
        Value of the option; empty if it has none.
    """

    before: Trial
    after: Trial
    value: str = ""

    @property
    def gain(self) -> float | None:
        """Gain in requests per second; ``None`` if one of the servers failed."""
        return self.after.speed / self.before.speed - 1 if self.before.speed and self.after.speed else None


class _Search:
    """Tries variants and remembers what each option brought.

    Parameters
    ----------
    measure : Callable[[Variant], Trial]
        Runs a server and measures it.
    defaults : Trial
        Measurement without any option.
    max_api_servers : int
        Most API servers to try.
    """

    def __init__(self, measure: Callable[[Variant], Trial], defaults: Trial, max_api_servers: int) -> None:
        self._measure: Callable[[Variant], Trial] = measure
        self._max_api_servers: int = max_api_servers
        self._by_options: dict[frozenset[tuple[str, str]], Trial] = {frozenset(): defaults}
        self.trials: list[Trial] = [defaults]
        self.steps: dict[str, _Step] = {}
        """Last measurement of each option, by its name."""
        self.differing: set[str] = set()
        """Options that were expected to keep the answers and did not."""

    def climb(self, best: Trial, switches: Sequence[Switch], *, keep_answers: bool) -> Trial:
        """Add one change after another while they help.

        Parameters
        ----------
        best : Trial
            Where to start.
        switches : Sequence[Switch]
            Options of the model to try.
        keep_answers : bool
            Refuse those that change more answers than chance does.

        Returns
        -------
        Trial
            The best server found.
        """
        for switch in switches:
            now = best.variant.switches
            if switch.option in now or (switch.needs is not None and switch.needs not in now):
                continue
            kept = tuple(option for option in now if option not in switch.replaces)
            trial = self._try(best, replace(best.variant, switches=(*kept, switch.option)), switch.option)
            same, compared = best.same_answers(trial)
            if keep_answers and compared - same > _MOST_CHANCE * compared:
                self.differing.add(switch.option)
            elif _is_better(trial, best):
                best = trial
        return self._add_batches(self._add_processes(best))

    def _add_processes(self, best: Trial) -> Trial:
        """Try a process for the engine and more API servers.

        Parameters
        ----------
        best : Trial
            Where to start.

        Returns
        -------
        Trial
            The best server found.
        """
        if self._max_api_servers >= 1 and not best.variant.has_own_process:
            trial = self._try(best, replace(best.variant, has_own_process=True), "--engine", "process")
            best = trial if _is_better(trial, best) else best
        for count in range(best.variant.api_servers + 1, self._max_api_servers + 1):
            variant = replace(best.variant, has_own_process=True, api_servers=count)
            trial = self._try(best, variant, "--api-server-count", str(count))
            if not _is_better(trial, best):
                break
            best = trial
        return best

    def _add_batches(self, best: Trial) -> Trial:
        """Double the limits of batches that are full.

        Parameters
        ----------
        best : Trial
            Where to start.

        Returns
        -------
        Trial
            The best server found.
        """
        while larger := _larger_batches(best):
            variant = replace(best.variant, batch_sizes={**best.variant.batch_sizes, **larger})
            trial = self._try(best, variant, "--max-batch-size", variant.parts["--max-batch-size"])
            if not _is_better(trial, best):
                break
            best = trial
        return best

    def prune(self, best: Trial) -> Trial:
        """Leave out each option once, and for good if it is not missed.

        Parameters
        ----------
        best : Trial
            Result of the search.

        Returns
        -------
        Trial
            The same or a simpler server, about as fast.
        """
        # Compared with the first one, so that small losses do not add up.
        least = best.speed * (1 - _MOST_LOSS)
        for option, value in best.variant.parts.items():
            trial = self._run(best.variant.without(option))
            self.steps[option] = _Step(trial, best, value)
            if trial.speed >= least:
                best = trial
        return best

    def _try(self, before: Trial, variant: Variant, option: str, value: str = "") -> Trial:
        """Measure a change and note what it brought.

        Parameters
        ----------
        before : Trial
            The server without it.
        variant : Variant
            The options with it.
        option : str
            Option that changes.
        value : str
            Its value, if it has one.

        Returns
        -------
        Trial
            The server with the change.
        """
        trial = self._run(variant)
        step = _Step(before, trial, value)
        # One more API server that brings nothing must not hide what the ones before it brought.
        known = self.steps.get(option)
        if not value or known is None or _is_better(trial, before):
            self.steps[option] = step
        return trial

    def _run(self, variant: Variant) -> Trial:
        """Measure a variant, or take the result if it has run already.

        Parameters
        ----------
        variant : Variant
            The options.

        Returns
        -------
        Trial
            The measurements.
        """
        key = frozenset(variant.parts.items())
        if key not in self._by_options:
            self._by_options[key] = self._measure(variant)
            self.trials.append(self._by_options[key])
        return self._by_options[key]

    def advise(self, careful: Trial, fastest: Trial, switches: Sequence[Switch]) -> list[Advice]:
        """Say about each option whether to use it.

        Parameters
        ----------
        careful : Trial
            The fastest server with the same answers.
        fastest : Trial
            The fastest one of all.
        switches : Sequence[Switch]
            Options that were to be tried.

        Returns
        -------
        list[Advice]
            One for each option, the useful ones first.
        """
        wanted = fastest.variant.parts
        advice: list[Advice] = []
        for option, step in self.steps.items():
            if option == "--engine" and "--api-server-count" in wanted:
                continue  # Several API servers include it.
            label = f"{option} {step.value}".strip()
            if step.after.problem is not None:
                advice.append(Advice(label, f"failed: {_reason(step.after.problem)}"))
                continue
            rivals = [name for name in step.before.variant.switches if name not in step.after.variant.switches]
            if option in wanted:
                verdict = "turn on"
            elif option in careful.variant.parts:
                verdict = "only if the answers must stay the same"
            elif rivals:
                is_slower = step.gain is not None and step.gain <= -MIN_GAIN
                verdict = f"leave off: {rivals[0]} is {'faster' if is_slower else 'as fast'}"
            elif step.gain is None or abs(step.gain) < MIN_GAIN:
                verdict = "leave off: makes no difference"
            elif step.gain < 0:
                verdict = "leave off: slower"
            else:
                verdict = "leave off: not needed with the others"
            same = step.before.same_answers(step.after)
            advice.append(Advice(label, verdict, step.gain, same, is_wanted=option in wanted))
        advice += [
            Advice(switch.option, f"not tried: only matters with {switch.needs}")
            for switch in switches
            if switch.option not in self.steps
        ]
        return sorted(advice, key=lambda item: (not item.is_wanted, item.gain is None, -(item.gain or 0)))


def _is_better(trial: Trial, best: Trial) -> bool:
    """Tell whether a change is worth it.

    Parameters
    ----------
    trial : Trial
        The server with the change.
    best : Trial
        The server without it.

    Returns
    -------
    bool
        Whether it answers clearly more requests.
    """
    return trial.speed >= best.speed * (1 + MIN_GAIN)


def _reason(problem: str) -> str:
    r"""Shorten the output of a server that did not start.

    Parameters
    ----------
    problem : str
        Message with the end of the output.

    Returns
    -------
    str
        The last line, which has the error.

    Examples
    --------
    >>> _reason("The server did not start: Loading\nError: --cuda-graphs is only for detection.")
    '--cuda-graphs is only for detection.'
    """
    return problem.strip().splitlines()[-1].removeprefix("Error: ")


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

            # Together, as under load: a batch must not change the answers either.
            answers = asyncio.run(
                fetch_answers(url, path, payloads[:_MOST_COMPARED], concurrency=clients, api_key=api_key)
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
    return Trial(variant, alone, loaded, limits, is_generator_busy=share >= _GENERATOR_BUSY, answers=answers)


def has_nvidia_gpu(device: str = "auto") -> bool:
    """Tell whether PyTorch would run a model on an NVIDIA GPU.

    Parameters
    ----------
    device : str
        Option ``--device`` of the preset.

    Returns
    -------
    bool
        For ``"auto"``, whether PyTorch sees one.
    """
    if device != "auto":
        return device.startswith("cuda")
    # In a process of its own, so that this one stays small and off the GPU.
    code = "import sys, torch; sys.exit(not torch.cuda.is_available())"
    return subprocess.run([sys.executable, "-P", "-c", code], capture_output=True, check=False).returncode == 0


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
