"""Load a running server and measure what batching gives.

Clients send requests in a closed loop: each one sends its next request when
the previous one is answered. At every level of concurrency the result has two
views::

    clients   throughput and latency
    server    batch sizes, how busy the model thread was, CPU time

The second view explains the first. A model that is busy all the time is the
bottleneck. One that waits while the server uses many CPU cores is starved by
decoding and postprocessing, and a faster GPU would not help.

The HTTP client is a few lines over asyncio streams. General clients cost more
CPU per request than the server does, so the benchmark would measure them.
"""

import asyncio
import json
import math
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from anybatch.errors import AnyBatchError

_METRIC = re.compile(r'^([a-z_:]+)(?:\{stage="([^"]*)"\})? ([0-9.e+-]+)$', re.MULTILINE)


class BenchError(AnyBatchError):
    """The benchmark cannot run: no server, or it rejects the requests."""


@dataclass(frozen=True, slots=True)
class Payload:
    """A request body that is sent over and over.

    Attributes
    ----------
    content_type : str
        Value of the ``Content-Type`` header.
    body : bytes
        The body.
    """

    content_type: str
    body: bytes


@dataclass(frozen=True, slots=True)
class StageLoad:
    """How a batched stage was used during a run.

    Attributes
    ----------
    mean_batch : float
        Mean number of items in a batch.
    busy : float
        Share of the time the stage kept the model thread busy. A batch counts
        when it ends, so with slow batches the value can slightly exceed 1.
    """

    mean_batch: float
    busy: float


@dataclass(frozen=True, slots=True)
class LevelResult:
    """Measurements at one level of concurrency.

    Attributes
    ----------
    concurrency : int
        Number of clients.
    requests : int
        Requests answered successfully within the measurement.
    errors : Mapping[int, int]
        Failed requests by HTTP status.
    requests_per_second : float
        Successful requests per second. A request that was only partly within
        the measurement counts in part, so this is not exactly `requests`
        divided by the duration.
    p50_ms : float
        Median latency.
    p95_ms : float
        95th percentile of the latency.
    p99_ms : float
        99th percentile of the latency.
    stages : Mapping[str, StageLoad]
        Use of the model by stage.
    server_cpu_cores : float | None
        CPU cores the server used on average, or ``None`` where the platform
        does not report it.
    """

    concurrency: int
    requests: int
    errors: Mapping[int, int]
    requests_per_second: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    stages: Mapping[str, StageLoad]
    server_cpu_cores: float | None


class _Connection:
    """A keep-alive HTTP/1.1 connection to an anybatch server.

    It understands only what that server sends: responses with a
    ``Content-Length``.

    Parameters
    ----------
    url : str
        Address of the server, ``http://host:port``.
    api_key : str | None
        Key to send with every request.
    """

    def __init__(self, url: str, api_key: str | None) -> None:
        parts = urlsplit(url)
        if parts.scheme != "http" or not parts.hostname:
            raise BenchError(f"The address must look like http://host:port, got {url!r}.")
        self._host: str = parts.hostname
        self._port: int = parts.port or 80
        self._headers: str = f"Host: {parts.netloc}\r\n"
        if api_key:
            self._headers += f"Authorization: Bearer {api_key}\r\n"
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None

    async def send(self, method: str, path: str, payload: Payload | None = None) -> tuple[int, bytes]:
        """Send a request and read the response.

        Parameters
        ----------
        method : str
            HTTP method.
        path : str
            Path of the request.
        payload : Payload | None
            Body, if any.

        Returns
        -------
        tuple[int, bytes]
            Status and body.

        Raises
        ------
        BenchError
            If the server cannot be reached or closes the connection.
        """
        head = f"{method} {path} HTTP/1.1\r\n{self._headers}"
        body = b""
        if payload is not None:
            head += f"Content-Type: {payload.content_type}\r\n"
            body = payload.body
        head += f"Content-Length: {len(body)}\r\n\r\n"
        try:
            if self._reader is None or self._writer is None:
                self._reader, self._writer = await asyncio.open_connection(self._host, self._port)
            self._writer.write(head.encode() + body)
            await self._writer.drain()
            response = (await self._reader.readuntil(b"\r\n\r\n")).decode("latin-1").lower()
            length = re.search(r"\r\ncontent-length: *(\d+)", response)
            content = await self._reader.readexactly(int(length[1]) if length else 0)
        except (OSError, asyncio.IncompleteReadError) as exc:
            self.close()
            raise BenchError(f"No answer from http://{self._host}:{self._port} ({type(exc).__name__}).") from exc
        return int(response.split(" ", 2)[1]), content

    def close(self) -> None:
        """Close the connection; the next request opens a new one."""
        if self._writer is not None:
            self._writer.close()
        self._reader = self._writer = None


def file_payload(path: Path, params: Mapping[str, str]) -> Payload:
    """Build an upload of one file.

    Parameters
    ----------
    path : Path
        File to send.
    params : Mapping[str, str]
        Parameters of the model.

    Returns
    -------
    Payload
        A ``multipart/form-data`` body.
    """
    boundary = uuid.uuid4().hex
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        for name, value in params.items()
    ]
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="input"\r\n'.encode()
        + b"Content-Type: application/octet-stream\r\n\r\n"
        + path.read_bytes()
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode())
    return Payload(f"multipart/form-data; boundary={boundary}", b"".join(parts))


def json_payload(value: str, params: Mapping[str, str]) -> Payload:
    """Build a JSON request, for models that do not take files.

    Parameters
    ----------
    value : str
        The ``input`` field: JSON, or plain text if it does not parse.
    params : Mapping[str, str]
        Parameters of the model.

    Returns
    -------
    Payload
        An ``application/json`` body.
    """
    try:
        parsed: object = json.loads(value)
    except ValueError:
        parsed = value
    return Payload("application/json", json.dumps({**params, "input": parsed}).encode())


async def find_endpoint(url: str, api_key: str | None = None) -> tuple[str, str]:
    """Ask a server what it serves.

    Parameters
    ----------
    url : str
        Address of the server.
    api_key : str | None
        Key of the server.

    Returns
    -------
    tuple[str, str]
        Name of the model and path of its endpoint.

    Raises
    ------
    BenchError
        If the server does not answer like anybatch.
    """
    connection = _Connection(url, api_key)
    try:
        status, body = await connection.send("GET", "/v1/models")
    finally:
        connection.close()
    if status != 200:
        raise BenchError(f"{url}/v1/models answered {status}: {body[:200].decode(errors='replace')}")
    try:
        model = json.loads(body)["data"][0]
        return str(model["id"]), f"/v1/{model['task']}"
    except (ValueError, LookupError, TypeError) as exc:
        raise BenchError(f"{url} is not an anybatch server.") from exc


async def run_level(
    url: str,
    path: str,
    payloads: Sequence[Payload],
    *,
    concurrency: int,
    seconds: float,
    warmup_seconds: float = 1.0,
    api_key: str | None = None,
) -> LevelResult:
    """Measure one level of concurrency.

    Parameters
    ----------
    url : str
        Address of the server.
    path : str
        Path of the endpoint.
    payloads : Sequence[Payload]
        Requests to send in turn; not empty.
    concurrency : int
        Number of clients.
    seconds : float
        Duration of the measurement. Requests that started in time are waited
        for; when they finish late, they count in part for the throughput and
        not at all for the latency.
    warmup_seconds : float
        Shortest load before the measurement. It lasts until every client has
        got an answer, so that slow models are measured with full queues too.
    api_key : str | None
        Key of the server.

    Returns
    -------
    LevelResult
        The measurements.

    Raises
    ------
    BenchError
        If the server goes away or no request succeeds.
    """
    clock = time.perf_counter
    # Known only after the warm-up; until then the clients keep sending.
    begins = ends = math.inf
    waiting = concurrency
    is_warm = asyncio.Event()
    succeeded: list[tuple[float, float]] = []
    errors: dict[int, int] = {}
    sample_error = b""

    async def client(index: int) -> None:
        """Send requests until the time is up.

        Parameters
        ----------
        index : int
            Number of the client, which picks its first payload.
        """
        nonlocal sample_error, waiting
        is_first = True
        connection = _Connection(url, api_key)
        try:
            while (started := clock()) < ends:
                status, body = await connection.send("POST", path, payloads[index % len(payloads)])
                finished = clock()
                index += 1
                if is_first:
                    is_first = False
                    waiting -= 1
                    if not waiting:
                        is_warm.set()
                if status == 200:
                    succeeded.append((started, finished))
                else:
                    if begins <= finished <= ends:
                        errors[status] = errors.get(status, 0) + 1
                    sample_error = body
                    # An overloaded server answers 429 at once; without a pause
                    # the clients would only measure how fast it says no.
                    await asyncio.sleep(0.05)
        finally:
            connection.close()

    async def observe() -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], float], float]:
        """Wait for the end of the warm-up and read the server's metrics at both ends of the measurement.

        Returns
        -------
        tuple[dict[tuple[str, str], float], dict[tuple[str, str], float], float]
            Metrics before and after, and the seconds between.
        """
        nonlocal begins, ends
        connection = _Connection(url, api_key)
        try:
            _ = await asyncio.gather(is_warm.wait(), asyncio.sleep(warmup_seconds))
            begins = clock()
            ends = begins + seconds
            before, first = await _read_metrics(connection), clock()
            # The server drops connections that are idle for a few seconds.
            connection.close()
            await asyncio.sleep(ends - clock())
            after, last = await _read_metrics(connection), clock()
        finally:
            connection.close()
        return before, after, last - first

    observing = asyncio.create_task(observe())
    clients = [asyncio.create_task(client(index)) for index in range(concurrency)]
    try:
        _ = await asyncio.gather(observing, *clients)
    finally:
        for task in (observing, *clients):
            _ = task.cancel()
        _ = await asyncio.gather(observing, *clients, return_exceptions=True)
    latencies = sorted(finished - started for started, finished in succeeded if begins <= finished <= ends)
    if not latencies:
        hint = sample_error[:300].decode(errors="replace") or f"none finished within {seconds:g} s"
        raise BenchError(f"No request succeeded with {concurrency} clients: {hint}")
    before, after, elapsed = observing.result()
    return LevelResult(
        concurrency=concurrency,
        requests=len(latencies),
        errors=errors,
        requests_per_second=_throughput(succeeded, begins, ends),
        p50_ms=percentile(latencies, 50) * 1000,
        p95_ms=percentile(latencies, 95) * 1000,
        p99_ms=percentile(latencies, 99) * 1000,
        stages=_stage_loads(before, after, elapsed),
        server_cpu_cores=_cpu_cores(before, after, elapsed),
    )


async def fetch_answers(
    url: str, path: str, payloads: Sequence[Payload], *, concurrency: int, api_key: str | None = None
) -> list[object | None]:
    """Send every request once and keep what the model says.

    Parameters
    ----------
    url : str
        Address of the server.
    path : str
        Path of the endpoint.
    payloads : Sequence[Payload]
        The requests.
    concurrency : int
        How many to send at a time, so that they share batches as under load.
    api_key : str | None
        Key of the server.

    Returns
    -------
    list[object | None]
        The outputs in the order of `payloads`, without usage and timings;
        ``None`` for a request that was refused.
    """
    answers: list[object | None] = [None] * len(payloads)
    waiting = iter(enumerate(payloads))

    async def client() -> None:
        """Send requests until none is left."""
        connection = _Connection(url, api_key)
        try:
            for index, payload in waiting:
                status, body = await connection.send("POST", path, payload)
                if status == 200:
                    content = json.loads(body)
                    # /v1/rerank answers with `results`.
                    answers[index] = content["data"] if "data" in content else content["results"]
        finally:
            connection.close()

    _ = await asyncio.gather(*(client() for _ in range(min(concurrency, len(payloads)))))
    return answers


def _throughput(requests: Sequence[tuple[float, float]], begins: float, ends: float) -> float:
    """Compute the requests per second of a period, counting each by its share within the period.

    Counting whole requests by their end would be off by up to a batch at each
    end of the period, which is a lot when a batch takes seconds.

    Parameters
    ----------
    requests : Sequence[tuple[float, float]]
        Start and end of each request, in seconds.
    begins : float
        Start of the period.
    ends : float
        End of the period.

    Returns
    -------
    float
        Requests per second.

    Examples
    --------
    One client whose requests take 4 seconds, measured for 6:

    >>> _throughput([(0.0, 4.0), (4.0, 8.0), (8.0, 12.0)], 4.0, 10.0)
    0.25
    """
    shares = (
        (min(finished, ends) - max(started, begins)) / (finished - started)
        for started, finished in requests
        if finished > begins and started < ends
    )
    return sum(shares) / (ends - begins)


def percentile(ordered: Sequence[float], percent: float) -> float:
    """Find a percentile by the nearest rank.

    Parameters
    ----------
    ordered : Sequence[float]
        Values in ascending order; not empty.
    percent : float
        From 0 to 100.

    Returns
    -------
    float
        A value from the sequence.

    Examples
    --------
    >>> percentile([1.0, 2.0, 3.0, 4.0], 50), percentile([1.0, 2.0, 3.0, 4.0], 99)
    (2.0, 4.0)
    """
    rank = -(-len(ordered) * percent // 100)
    return ordered[max(0, int(rank) - 1)]


async def _read_metrics(connection: _Connection) -> dict[tuple[str, str], float]:
    """Fetch the metrics that have no label or only ``stage``.

    Parameters
    ----------
    connection : _Connection
        Connection to the server.

    Returns
    -------
    dict[tuple[str, str], float]
        Values by metric and stage; the stage is empty without the label.
    """
    _, body = await connection.send("GET", "/metrics")
    return {(name, stage): float(value) for name, stage, value in _METRIC.findall(body.decode())}


def _stage_loads(
    before: Mapping[tuple[str, str], float], after: Mapping[tuple[str, str], float], elapsed: float
) -> dict[str, StageLoad]:
    """Compute the use of every stage from two readings.

    Parameters
    ----------
    before : Mapping[tuple[str, str], float]
        Metrics at the start.
    after : Mapping[tuple[str, str], float]
        Metrics at the end.
    elapsed : float
        Seconds between them.

    Returns
    -------
    dict[str, StageLoad]
        Loads by stage, without stages that ran no batch.
    """

    def change(name: str, stage: str) -> float:
        """Subtract the first reading from the second.

        Parameters
        ----------
        name : str
            Metric.
        stage : str
            Stage.

        Returns
        -------
        float
            Growth of the metric.
        """
        return after.get((name, stage), 0.0) - before.get((name, stage), 0.0)

    loads: dict[str, StageLoad] = {}
    for name, stage in after:
        batches = change("anybatch:batch_size_count", stage)
        if name == "anybatch:batch_size_count" and batches:
            busy = change("anybatch:infer_seconds_sum", stage) / elapsed
            loads[stage] = StageLoad(change("anybatch:batch_size_sum", stage) / batches, busy)
    return loads


def _cpu_cores(
    before: Mapping[tuple[str, str], float], after: Mapping[tuple[str, str], float], elapsed: float
) -> float | None:
    """Compute how many cores the server kept busy.

    Parameters
    ----------
    before : Mapping[tuple[str, str], float]
        Metrics at the start.
    after : Mapping[tuple[str, str], float]
        Metrics at the end.
    elapsed : float
        Seconds between them.

    Returns
    -------
    float | None
        Mean number of cores; ``None`` if the server does not report it.
    """
    key = ("process_cpu_seconds_total", "")
    return (after[key] - before[key]) / elapsed if key in before and key in after else None
