"""Background jobs: requests that are answered at once and computed later.

A job is stored before the client gets its id, and every finished input is
stored on its own, so a restart loses nothing but the batches in progress::

    POST /v1/<task>  ──> JobStore.create ──> 202 with the id
                              │
         ┌────────────────────┘
         v
    JobRunner: claim inputs ──> Engine, behind other requests ──> JobStore.finish
                                                                       │
    GET /v1/jobs/<id>  <───────────────────────────────────────────────┘

The runner knows only the :class:`JobStore` interface. There are two stores:
:class:`anybatch.server.sqlite_jobs.SqliteJobStore` for one server, and
:class:`anybatch.server.redis_jobs.RedisJobStore`, which several can share.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from enum import StrEnum
from typing import Generic, Protocol

import structlog
from pydantic_core import to_json

from anybatch.engine import Engine
from anybatch.errors import EngineStoppedError, InvalidInputError
from anybatch.model import InputT, ParamsT
from anybatch.server.logs import exception_field
from anybatch.server.metrics import ServerMetrics

MAX_ATTEMPTS = 3
"""How often an input may be started without an outcome before it is given up."""

_RETRY_SECONDS = 5.0
_CLEANUP_SECONDS = 60.0
_CATCH_UP_SECONDS = 0.1
_COUNT_SECONDS = 1.0

_logger = structlog.get_logger("anybatch.server")


class JobStatus(StrEnum):
    """Life of a job; the last three are final."""

    QUEUED = "queued"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class Job:
    """State of a job.

    Attributes
    ----------
    id : str
        Id given to the client.
    client : str | None
        Name of the client that created it; ``None`` if the API was open.
    model : str
        Served name of the model.
    status : JobStatus
        ``FAILED`` only if every input failed.
    total : int
        Number of inputs.
    completed : int
        Inputs with a result.
    failed : int
        Inputs with an error.
    created_at : float
        Unix time of the request.
    finished_at : float | None
        Unix time at which the job reached its final status.
    tokens : int | None
        Tokens of the completed inputs; ``None`` if the model counts none.
    """

    id: str
    client: str | None
    model: str
    status: JobStatus
    total: int
    completed: int
    failed: int
    created_at: float
    finished_at: float | None
    tokens: int | None = None


@dataclass(frozen=True, slots=True)
class JobInput:
    """One input of a job, handed out to be computed.

    Attributes
    ----------
    job_id : str
        Job it belongs to.
    index : int
        Position in the request.
    raw : object
        What the client sent: ``bytes`` of a file, or a JSON value.
    params : Mapping[str, object]
        Parameters of the job.
    attempts : int
        How often it has been handed out, this time included. More than
        :data:`MAX_ATTEMPTS` means that it probably crashes the server.
    """

    job_id: str
    index: int
    raw: object
    params: Mapping[str, object]
    attempts: int


class JobStoreFullError(Exception):
    """The inputs of a new job do not fit into the store now."""


class JobStoreUnavailableError(Exception):
    """The service that keeps the jobs does not answer now."""


class JobStore(Protocol):
    """Keeps jobs, their inputs, and their results.

    Every method is atomic: a crash leaves all of its effect or none.

    Attributes
    ----------
    poll_seconds : float | None
        How often to look for work that came from another server; ``None`` if
        only this one uses the store.
    """

    poll_seconds: float | None

    async def create(
        self, job_id: str, client: str | None, inputs: Sequence[object], params: Mapping[str, object]
    ) -> Job:
        """Store a new job; it survives a crash once this returns.

        Parameters
        ----------
        job_id : str
            Id that no other job has.
        client : str | None
            Who may see the job.
        inputs : Sequence[object]
            ``bytes`` or JSON values; at least one.
        params : Mapping[str, object]
            Parameters as JSON values.

        Returns
        -------
        Job
            The job, queued.

        Raises
        ------
        JobStoreFullError
            If the store holds too many unfinished inputs.
        """
        ...

    async def get(self, job_id: str) -> Job | None:
        """Look a job up.

        Parameters
        ----------
        job_id : str
            Id of the job.

        Returns
        -------
        Job | None
            Its state, or ``None`` if there is no such job any more.
        """
        ...

    async def results(self, job_id: str) -> list[bytes]:
        """Read what has been computed.

        Parameters
        ----------
        job_id : str
            Id of the job.

        Returns
        -------
        list[bytes]
            JSON as given to :meth:`finish`, in the order of the inputs.
            Unfinished ones are left out.
        """
        ...

    async def claim(self, limit: int) -> list[JobInput]:
        """Take inputs to compute; nobody else gets them.

        Jobs advance side by side: a small job does not wait for a large one
        that was created earlier.

        Parameters
        ----------
        limit : int
            Most inputs to take.

        Returns
        -------
        list[JobInput]
            Empty if nothing is waiting.
        """
        ...

    async def finish(
        self, job_id: str, index: int, entry: bytes, *, is_error: bool, tokens: int | None = None
    ) -> Job | None:
        """Replace a claimed input with its outcome.

        Parameters
        ----------
        job_id : str
            Id of the job.
        index : int
            Position of the input.
        entry : bytes
            JSON for the ``data`` list.
        is_error : bool
            Whether the input failed.
        tokens : int | None
            Tokens of the input, if the model counts them.

        Returns
        -------
        Job | None
            The new state, or ``None`` if the job was cancelled meanwhile or
            the outcome is already there.
        """
        ...

    async def cancel(self, job_id: str) -> bool:
        """Drop the unfinished inputs of a job; its results stay.

        Parameters
        ----------
        job_id : str
            Id of the job.

        Returns
        -------
        bool
            ``False`` if there was nothing to cancel: the job is finished or
            does not exist.
        """
        ...

    async def count_unfinished(self) -> int:
        """Count the jobs that are queued or in progress.

        Returns
        -------
        int
            Number of jobs.
        """
        ...

    async def delete_expired(self) -> int:
        """Delete the jobs that finished too long ago.

        Returns
        -------
        int
            Number of deleted jobs.
        """
        ...

    async def close(self) -> None:
        """Return claimed inputs to the queue and free the resources."""
        ...


class Pace:
    """Spreads starts evenly over time, at most so many per minute.

    Evenly, because a minute's worth at once would fill large batches, and
    those are what holds up other requests.

    Parameters
    ----------
    per_minute : float
        Most starts per minute.

    Raises
    ------
    ValueError
        If it is not positive.

    Examples
    --------
    >>> pace = Pace(60)
    >>> pace.due(now=100.0)
    1
    >>> pace.start(1)
    >>> pace.due(now=100.5), pace.seconds_left(now=100.5)
    (0, 0.5)
    """

    def __init__(self, per_minute: float) -> None:
        if per_minute <= 0:
            raise ValueError(f"The number of inputs per minute must be positive, got {per_minute}.")
        self._interval: float = 60 / per_minute
        self._next_at: float = float("-inf")

    def due(self, now: float) -> int:
        """Count the starts allowed now.

        Parameters
        ----------
        now : float
            Monotonic time.

        Returns
        -------
        int
            More than one only to make up for a short delay: time without
            work is not saved up.
        """
        if now - self._next_at > max(_CATCH_UP_SECONDS, self._interval):
            self._next_at = now
        return 0 if now < self._next_at else int((now - self._next_at) / self._interval) + 1

    def start(self, count: int) -> None:
        """Take note of starts.

        Parameters
        ----------
        count : int
            How many; no more than :meth:`due` allowed.
        """
        self._next_at += count * self._interval

    def seconds_left(self, now: float) -> float:
        """Tell when the next start is due.

        Parameters
        ----------
        now : float
            Monotonic time.

        Returns
        -------
        float
            Seconds from `now`; 0 if it is due.
        """
        return max(0.0, self._next_at - now)


class JobRunner(Generic[InputT, ParamsT]):
    """Feeds the inputs of stored jobs to the engine.

    Parameters
    ----------
    engine : Engine[InputT, ParamsT]
        Engine to compute with; has to run between :meth:`start` and
        :meth:`stop`.
    store : JobStore
        Where the jobs are. The runner closes it when it stops.
    metrics : ServerMetrics
        Metrics to update.
    encode : Callable[[int, object], bytes]
        Turns the position of an input and the model's output into JSON for
        the ``data`` list.
    encode_error : Callable[[int, int, str], bytes]
        The same for an input that failed, from its position, an HTTP status,
        and a message for the client.
    pace : Pace | None
        Limits how many inputs start per minute, over all jobs. How many run
        at a time is up to the engine, see ``Engine.background_limit``.
    """

    def __init__(
        self,
        engine: Engine[InputT, ParamsT],
        store: JobStore,
        metrics: ServerMetrics,
        *,
        encode: Callable[[int, object], bytes],
        encode_error: Callable[[int, int, str], bytes],
        pace: Pace | None = None,
    ) -> None:
        self._engine: Engine[InputT, ParamsT] = engine
        self._store: JobStore = store
        self._metrics: ServerMetrics = metrics
        self._encode: Callable[[int, object], bytes] = encode
        self._encode_error: Callable[[int, int, str], bytes] = encode_error
        self._pace: Pace | None = pace
        self._wakeup: asyncio.Event = asyncio.Event()
        self._running: dict[asyncio.Task[None], str] = {}
        self._loops: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        """Continue the jobs in the store and begin accepting new ones."""
        unfinished = await self._store.count_unfinished()
        if unfinished:
            _logger.info("jobs_resumed", jobs=unfinished)
        self._loops = [asyncio.create_task(self._feed()), asyncio.create_task(self._clean_up())]

    async def stop(self) -> None:
        """Stop computing and close the store; unfinished jobs stay in it."""
        tasks = [*self._loops, *self._running]
        for task in tasks:
            _ = task.cancel()
        _ = await asyncio.gather(*tasks, return_exceptions=True)
        await self._store.close()

    async def update_metrics(self) -> None:
        """Count the unfinished jobs, which another server may have finished.

        If the store does not answer, the metric keeps its last value: the
        others are needed most when something is broken.
        """
        try:
            async with asyncio.timeout(_COUNT_SECONDS):
                self._metrics.jobs_unfinished.set(await self._store.count_unfinished())
        except Exception as exc:
            _logger.warning("job_store_failed", **exception_field(exc))

    async def submit(
        self, job_id: str, client: str | None, inputs: Sequence[object], params: Mapping[str, object]
    ) -> Job:
        """Accept a job.

        Parameters
        ----------
        job_id : str
            New id.
        client : str | None
            Who may see the job.
        inputs : Sequence[object]
            Raw inputs; at least one. Each is checked when its turn comes.
        params : Mapping[str, object]
            Request parameters.

        Returns
        -------
        Job
            The job, queued.

        Raises
        ------
        InvalidInputError
            If a parameter is unknown or invalid.
        EngineStoppedError
            If the server is stopping.
        JobStoreFullError
            If too much work is stored already.
        """  # noqa: DOC502  (raised by the engine and the store)
        # Without inputs the engine only checks the parameters.
        _ = await self._engine.infer_many([], params)
        job = await self._store.create(job_id, client, inputs, params)
        self._wakeup.set()
        return job

    async def find(self, job_id: str, client: str | None) -> Job | None:
        """Look up a job on behalf of a client.

        Parameters
        ----------
        job_id : str
            Id from the client.
        client : str | None
            Who asks; ``None`` if the API is open.

        Returns
        -------
        Job | None
            ``None`` also for the job of another client, so that nobody can
            find out which ids exist.
        """
        job = await self._store.get(job_id)
        return job if job is not None and job.client == client else None

    async def results(self, job: Job) -> list[bytes]:
        """Read the results of a job.

        Parameters
        ----------
        job : Job
            A job from :meth:`find`.

        Returns
        -------
        list[bytes]
            JSON entries in the order of the inputs.
        """
        return await self._store.results(job.id)

    async def cancel(self, job: Job) -> Job | None:
        """Cancel a job; a finished one stays as it is.

        Parameters
        ----------
        job : Job
            A job from :meth:`find`.

        Returns
        -------
        Job | None
            The new state; ``None`` if the job has just expired.
        """
        if await self._store.cancel(job.id):
            _logger.info("job_cancelled", request_id=job.id, model=job.model)
        for task, job_id in self._running.items():
            if job_id == job.id:
                _ = task.cancel()
        return await self._store.get(job.id)

    async def _feed(self) -> None:
        """Keep the engine supplied until cancelled."""
        loop = asyncio.get_running_loop()
        while True:
            self._wakeup.clear()
            free = self._engine.background_limit - len(self._running)
            if free > 0 and self._pace is not None:
                free = min(free, self._pace.due(loop.time()))
                if free == 0:
                    await asyncio.sleep(self._pace.seconds_left(loop.time()))
                    continue
            claimed = await _persist(lambda free=free: self._store.claim(free)) if free > 0 else []
            if self._pace is not None:
                self._pace.start(len(claimed))
            for item in claimed:
                task = asyncio.create_task(self._run(item))
                self._running[task] = item.job_id
                task.add_done_callback(self._forget)
            if not claimed:
                with suppress(TimeoutError):
                    async with asyncio.timeout(self._store.poll_seconds):
                        _ = await self._wakeup.wait()

    def _forget(self, task: asyncio.Task[None]) -> None:
        """Free the place of a finished input.

        Parameters
        ----------
        task : asyncio.Task[None]
            Task that has ended.
        """
        del self._running[task]
        self._wakeup.set()

    async def _run(self, item: JobInput) -> None:
        """Compute one input and store its outcome.

        Parameters
        ----------
        item : JobInput
            Claimed input.
        """
        is_error = True
        tokens: int | None = None
        if item.attempts > MAX_ATTEMPTS:
            entry = self._encode_error(item.index, 500, f"The server stopped {MAX_ATTEMPTS} times on this input.")
            _logger.error("job_input_abandoned", request_id=item.job_id, index=item.index)
        else:
            request = self._engine.new_request(item.job_id, is_background=True)
            try:
                (output,) = await self._engine.infer_many([item.raw], item.params, request=request)
                entry = self._encode(item.index, output)
                is_error = False
                tokens = request.tokens
            except EngineStoppedError:
                # The input stays claimed; closing the store returns it.
                return
            except InvalidInputError as exc:
                entry = self._encode_error(item.index, 400, str(exc))
            except Exception as exc:
                _logger.error("job_input_failed", request_id=item.job_id, index=item.index, **exception_field(exc))
                entry = self._encode_error(item.index, 500, f"The model failed; request id {item.job_id}.")
        job = await _persist(
            lambda: self._store.finish(item.job_id, item.index, entry, is_error=is_error, tokens=tokens)
        )
        if job is None:
            return
        if not is_error:
            self._metrics.inputs.inc()
            self._metrics.tokens.inc(tokens or 0)
        if job.finished_at is not None:
            _logger.info(
                "job_finished",
                request_id=job.id,
                model=job.model,
                status=job.status.value,
                inputs=job.total,
                failed=job.failed,
                seconds=round(job.finished_at - job.created_at, 3),
                **({} if job.client is None else {"client": job.client}),
            )

    async def _clean_up(self) -> None:
        """Delete expired jobs once a minute until cancelled."""
        while True:
            deleted = await _persist(self._store.delete_expired)
            if deleted:
                _logger.info("jobs_expired", jobs=deleted)
            await asyncio.sleep(_CLEANUP_SECONDS)


def error_entry(head: Mapping[str, object], status: int, message: str) -> bytes:
    """Describe a failed input for the ``data`` list.

    Parameters
    ----------
    head : Mapping[str, object]
        Fields that every entry has.
    status : int
        HTTP status an ordinary request would have got.
    message : str
        Explanation for the client.

    Returns
    -------
    bytes
        JSON with the same ``error`` object as in a failed response.
    """
    kind = "server_error" if status >= 500 else "invalid_request_error"
    return to_json({**head, "error": {"message": message, "type": kind, "code": status}})


async def _persist[T](operation: Callable[[], Awaitable[T]]) -> T:
    """Repeat a store operation until it works, e.g. until the disk has space.

    Giving up would lose a computed result or leave the jobs standing still
    with nobody noticing.

    Parameters
    ----------
    operation : Callable[[], Awaitable[T]]
        Operation that is safe to repeat.

    Returns
    -------
    T
        Its result.
    """
    while True:
        try:
            return await operation()
        except Exception as exc:
            _logger.error("job_store_failed", retry_seconds=_RETRY_SECONDS, **exception_field(exc))
            await asyncio.sleep(_RETRY_SECONDS)
