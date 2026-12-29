"""Collect single items from concurrent requests into batches.

One :class:`Batcher` serves one stage of a model::

    request A: a1 a2 a3 ──┐   buckets by key       the slot is free
    request B: b1 ────────┼─> 640x640: a1 b1 a2 ──> take a batch ──> run_batch
    request C: c1 ────────┘   320x320: a3 c1

Decisions that shape it:

- A batch is composed after the model slot is acquired, not before. While the
  model is busy, items keep arriving, so batches grow under load without
  waiting for ``max_wait_ms``.
- A stage may start a batch and leave its results for later, as a GPU does.
  The next batch then starts while they are computed, but only if it is not
  smaller than the running one: otherwise batches would shrink, and that costs
  more than the pause between them. See :class:`ModelSlot`.
- Within a bucket, requests take turns item by item. A document with 500
  lines cannot hold back a receipt with 5.
- Overdue items go before full batches of another bucket. Otherwise a rare
  image size would starve behind a popular one.
- When a batch fails, it is split in halves until the failing items are
  isolated, so one bad input does not fail its neighbors. This also gets a
  batch that ran out of memory through in smaller parts.

The batcher runs on one event loop and knows nothing about threads: it awaits
`run_batch`, which the engine implements with the model thread.
"""

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Hashable, Iterable, Sequence, Sized
from dataclasses import dataclass
from typing import cast

import structlog

from anybatch.context import RequestContext, StageTiming, Step
from anybatch.errors import EngineStoppedError, InvalidInputError, StageError

# A timer can fire a rounding error before its deadline. Without a tolerance
# the loop would go back to sleep for a few attoseconds, over and over.
_CLOCK_TOLERANCE_SECONDS = 1e-6

_logger = structlog.get_logger(__name__)

# What a stage gives for a batch: the outputs, or a function that waits for them
# while the model may already start the next batch.
type Outcome[Out] = Sequence[Out] | Callable[[], Awaitable[Sequence[Out]]]


@dataclass(frozen=True, slots=True)
class BatchConfig:
    """Limits of one stage's batches.

    Attributes
    ----------
    max_batch_size : int
        Most items passed to the stage at once; at least 1. Limited in
        practice by GPU memory.
    max_wait_ms : float
        How long the oldest item may wait for company while the model is idle.
        ``0`` starts a batch immediately, which suits models faster than the
        wait itself. Under load the wait hardly matters: items collect while
        the model is busy.

    Raises
    ------
    ValueError
        If a limit is out of range.
    """

    max_batch_size: int = 32
    max_wait_ms: float = 5.0

    def __post_init__(self) -> None:
        """Reject limits that would make the batcher hang or spin."""
        if self.max_batch_size < 1:
            raise ValueError(f"max_batch_size must be at least 1, got {self.max_batch_size}.")
        if not 0 <= self.max_wait_ms < float("inf"):
            raise ValueError(f"max_wait_ms must be a finite number of at least 0, got {self.max_wait_ms}.")


@dataclass(frozen=True, slots=True)
class BatchReport:
    """Facts about a finished batch, for metrics.

    Attributes
    ----------
    stage : str
        Stage name.
    size : int
        Items in the batch.
    infer_seconds : float
        Run time, including any splitting. Time during which an earlier batch
        was still running is left out, so the sum over batches is the time the
        model was busy.
    queue_seconds : list[float]
        How long each item waited for the batch.
    """

    stage: str
    size: int
    infer_seconds: float
    queue_seconds: list[float]


@dataclass(eq=False, slots=True)
class _Pending[In, Out]:
    """An item waiting for its batch.

    Attributes
    ----------
    item : In
        Input of the stage.
    owner : RequestContext
        Request the item belongs to.
    enqueued_at : float
        Event loop time at which it was submitted.
    future : asyncio.Future[Out]
        Resolved with the item's own output; cancelled when the request is.
    tokens : int
        Length of the item; 0 if batches are not limited by it.
    """

    item: In
    owner: RequestContext
    enqueued_at: float
    future: asyncio.Future[Out]
    tokens: int = 0


@dataclass(frozen=True, slots=True)
class _Failure:
    """The outcome of an item that failed after its batch was split.

    Attributes
    ----------
    error : Exception
        Exception to raise in the request that owns the item.
    """

    error: Exception


class _Bucket[In, Out]:
    """Items that may share a batch, queued separately for each request.

    Background requests have queues of their own. They get only the places in
    a batch that the others leave free.

    Attributes
    ----------
    tokens : int
        Total length of the waiting items.
    """

    def __init__(self) -> None:
        self._queues: dict[RequestContext, deque[_Pending[In, Out]]] = {}
        self._background: dict[RequestContext, deque[_Pending[In, Out]]] = {}
        self._size: int = 0
        self.tokens: int = 0

    def __len__(self) -> int:
        """Count the waiting items.

        Returns
        -------
        int
            Items over all requests.
        """
        return self._size

    @property
    def is_background(self) -> bool:
        """Whether only background requests have items here."""
        return not self._queues

    def oldest_enqueued_at(self) -> float:
        """Find when the longest-waiting item was submitted.

        Returns
        -------
        float
            Event loop time. Background items count only if there are no
            others. Only valid for a bucket that is not empty.
        """
        return min(queue[0].enqueued_at for queue in (self._queues or self._background).values())

    def add(self, pending: _Pending[In, Out]) -> None:
        """Queue an item behind the others of the same request.

        Parameters
        ----------
        pending : _Pending[In, Out]
            Item to queue.
        """
        self._queues_of(pending.owner).setdefault(pending.owner, deque()).append(pending)
        self._size += 1
        self.tokens += pending.tokens

    def take(self, limit: int, max_tokens: int | None = None) -> list[_Pending[In, Out]]:
        """Remove up to `limit` items, one per request in turn.

        The turn order survives between calls, so a request skipped in this
        batch comes first in the next one. Background requests take turns
        among themselves, after all others.

        Parameters
        ----------
        limit : int
            Most items to take.
        max_tokens : int | None
            Most tokens to take, but at least one item. An item that does not
            fit ends the batch rather than letting shorter ones pass it, or a
            long text might wait forever.

        Returns
        -------
        list[_Pending[In, Out]]
            Taken items; shorter than `limit` when the bucket runs out.
        """
        taken: list[_Pending[In, Out]] = []
        tokens = 0
        is_full = False
        for queues in (self._queues, self._background):
            while queues and len(taken) < limit and not is_full:
                owner = next(iter(queues))
                following = tokens + queues[owner][0].tokens
                if taken and max_tokens is not None and following > max_tokens:
                    is_full = True
                    break
                tokens = following
                queue = queues.pop(owner)
                taken.append(queue.popleft())
                if queue:
                    # Re-inserting moves the request to the end of the dict.
                    queues[owner] = queue
        self._size -= len(taken)
        self.tokens -= tokens
        return taken

    def discard_cancelled(self, owner: RequestContext) -> None:
        """Drop the cancelled items of one request.

        Parameters
        ----------
        owner : RequestContext
            Request whose items to check. Its other items stay queued: a
            request may cancel one group of items and still await another.
        """
        queues = self._queues_of(owner)
        queue = queues.get(owner)
        if queue is None:
            return
        kept = deque(pending for pending in queue if not pending.future.cancelled())
        self._size -= len(queue) - len(kept)
        self.tokens -= sum(pending.tokens for pending in queue) - sum(pending.tokens for pending in kept)
        if kept:
            queues[owner] = kept
        else:
            del queues[owner]

    def _queues_of(self, owner: RequestContext) -> dict[RequestContext, deque[_Pending[In, Out]]]:
        """Choose the queues a request belongs to.

        Parameters
        ----------
        owner : RequestContext
            The request.

        Returns
        -------
        dict[RequestContext, deque[_Pending[In, Out]]]
            Queues of background requests, or those of all others.
        """
        return self._background if owner.is_background else self._queues


@dataclass(frozen=True, slots=True, eq=False)
class _Running:
    """A batch that the model has started and whose results are not there yet.

    Attributes
    ----------
    stage : str
        Its stage.
    size : int
        Items in it.
    started_at : float
        Event loop time at which it started.
    """

    stage: str
    size: int
    started_at: float


class ModelSlot:
    """Decides when the stages of one model may start a batch.

    Batches start one at a time. Most stages return with the results, so the
    next batch starts after that. A stage that leaves its results for later
    lets one more batch start meanwhile, and the model goes from one to the
    other without a pause.

    Attributes
    ----------
    lock : asyncio.Lock
        Held while a batch starts. Stages wait for it in turn, so they
        alternate.
    """

    def __init__(self) -> None:
        self.lock: asyncio.Lock = asyncio.Lock()
        self._running: list[_Running] = []
        # Stages with a batch that had to wait for the running ones.
        self._held: set[str] = set()
        self._busy_until: float = 0.0
        self._watchers: list[asyncio.Event] = []

    def watch(self, event: asyncio.Event) -> None:
        """Set an event whenever :meth:`has_room` may have changed.

        Parameters
        ----------
        event : asyncio.Event
            Event of a batcher.
        """
        self._watchers.append(event)

    def has_room(self, stage: str, size: int, waiting_since: float, limit: int) -> bool:
        """Decide whether a batch may start now.

        Parameters
        ----------
        stage : str
            Its stage.
        size : int
            Items that wait for it.
        waiting_since : float
            Event loop time at which the oldest of them was submitted.
        limit : int
            Largest batch of the stage.

        Returns
        -------
        bool
            Always true for an idle model. Next to a running batch, a smaller
            one waits, because more items may still come. When several stages
            have work, they take turns whatever the size, or a stage with
            small batches might never run.
        """
        if self._fits(stage, size, waiting_since, limit):
            self._held.discard(stage)
            return True
        self._held.add(stage)
        return False

    def withdraw(self, stage: str) -> None:
        """Note that a stage has no batch to start.

        Parameters
        ----------
        stage : str
            The stage.
        """
        self._held.discard(stage)

    def _fits(self, stage: str, size: int, waiting_since: float, limit: int) -> bool:
        """Apply the rules of :meth:`has_room`.

        Parameters
        ----------
        stage : str
            Stage of the batch.
        size : int
            Items that wait for it.
        waiting_since : float
            Event loop time at which the oldest of them was submitted.
        limit : int
            Largest batch of the stage.

        Returns
        -------
        bool
            Whether the batch may start now.
        """
        if not self._running:
            return True
        if len(self._running) > 1:
            return False
        (running,) = self._running
        if running.stage != stage:
            return size >= min(limit, running.size) or waiting_since <= running.started_at
        return size >= min(limit, running.size) and not self._held - {stage}

    def add(self, running: _Running) -> None:
        """Note a batch whose results are not there yet.

        Parameters
        ----------
        running : _Running
            The batch.
        """
        self._running.append(running)
        self._notify()

    def remove(self, running: _Running) -> None:
        """Note that the results of a batch are there, or that it failed.

        Parameters
        ----------
        running : _Running
            The batch, as given to :meth:`add`.
        """
        self._running.remove(running)
        self._notify()

    def count_busy(self, started_at: float, ended_at: float) -> float:
        """Measure how long a batch kept the model busy.

        Parameters
        ----------
        started_at : float
            Event loop time at which the batch started.
        ended_at : float
            Event loop time at which it ended.

        Returns
        -------
        float
            Seconds, without those counted for batches that ended before.
        """
        seconds = max(0.0, ended_at - max(started_at, self._busy_until))
        self._busy_until = max(self._busy_until, ended_at)
        return seconds

    def _notify(self) -> None:
        """Wake the batchers."""
        for event in self._watchers:
            event.set()


class Batcher[In, Out]:
    """Batch the items of one stage and return each output to its caller.

    Parameters
    ----------
    name : str
        Stage name, for errors, logs, and timings.
    run_batch : Callable[[list[In]], Awaitable[Outcome[Out]]]
        Runs the stage on a batch and returns one output per item, in order,
        or a function to await for them.
    config : BatchConfig
        Batch limits.
    key : Callable[[In], Hashable] | None
        Items share a batch only when their keys are equal, e.g. the image
        shape. Runs on the event loop for every item, so it must be cheap.
        ``None`` lets any items share a batch.
    slot : ModelSlot
        Stages of one model share it, which makes them take turns.
    max_tokens : int | None
        Most tokens in a batch, by ``len()`` of the items; one longer item
        runs alone. ``None`` for no such limit.
    on_batch : Callable[[BatchReport], None] | None
        Called on the event loop after every batch; must be quick.

    Notes
    -----
    Call :meth:`start` on the event loop that will submit items, and
    :meth:`close` before that loop ends.
    """

    def __init__(
        self,
        name: str,
        run_batch: Callable[[list[In]], Awaitable[Outcome[Out]]],
        *,
        config: BatchConfig,
        key: Callable[[In], Hashable] | None,
        slot: ModelSlot,
        max_tokens: int | None = None,
        on_batch: Callable[[BatchReport], None] | None = None,
    ) -> None:
        self._name: str = name
        self._run_batch: Callable[[list[In]], Awaitable[Outcome[Out]]] = run_batch
        self._config: BatchConfig = config
        self._key: Callable[[In], Hashable] | None = key
        self._slot: ModelSlot = slot
        self._max_tokens: int | None = max_tokens
        self._on_batch: Callable[[BatchReport], None] | None = on_batch
        self._buckets: dict[Hashable, _Bucket[In, Out]] = {}
        self._wakeup: asyncio.Event = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._collecting: set[asyncio.Task[None]] = set()
        self._is_closed: bool = False

    def start(self) -> None:
        """Start the background task that forms batches."""
        self._slot.watch(self._wakeup)
        self._task = asyncio.create_task(self._serve(), name=f"anybatch-{self._name}")

    async def close(self) -> None:
        """Stop forming batches and fail every unfinished item.

        Requests that still wait get :class:`EngineStoppedError`. A batch
        already on the model is abandoned, not interrupted. Safe to call more
        than once.
        """
        self._is_closed = True
        if self._task is not None:
            _ = self._task.cancel()
            _ = await asyncio.gather(self._task, return_exceptions=True)
        for task in self._collecting:
            _ = task.cancel()
        _ = await asyncio.gather(*self._collecting, return_exceptions=True)
        for bucket in self._buckets.values():
            self._fail_stopped(bucket.take(len(bucket)))
        self._buckets.clear()

    async def map(self, items: Iterable[In], owner: RequestContext) -> list[Out]:
        """Run every item through the stage, sharing batches with other requests.

        Parameters
        ----------
        items : Iterable[In]
            Inputs of one request. May be empty, and may exceed the maximum
            batch size.
        owner : RequestContext
            Request the items belong to.

        Returns
        -------
        list[Out]
            Outputs in the order of `items`.

        Raises
        ------
        EngineStoppedError
            If the batcher is closed, or closes before the items finish.
        InvalidInputError
            If the stage raised it for one of the items.
        StageError
            If the stage failed on one of the items in any other way. The
            request's remaining items are cancelled.
        """
        if self._is_closed:
            raise EngineStoppedError(f"Stage {self._name!r} is stopped.")
        loop = asyncio.get_running_loop()
        now = loop.time()
        # Keys first: if one of them fails, nothing has been queued yet.
        keyed_items = [(self._key(item) if self._key else None, self._count_tokens(item), item) for item in items]
        futures: list[asyncio.Future[Out]] = []
        try:
            # Inside, because a key that cannot be hashed fails only here.
            for key, tokens, item in keyed_items:
                future: asyncio.Future[Out] = loop.create_future()
                futures.append(future)
                self._buckets.setdefault(key, _Bucket()).add(_Pending(item, owner, now, future, tokens))
            self._wakeup.set()
            if len(futures) == 1:
                # The usual case, and gather() costs as much as the rest here.
                return [await futures[0]]
            return await asyncio.gather(*futures)
        except BaseException:
            # Cancellation, a timeout, or a failed sibling. Free the queued
            # items now: while the model is stuck they would pile up in memory.
            for future in futures:
                _ = future.cancel()
            self._discard_cancelled(owner)
            raise

    def _count_tokens(self, item: In) -> int:
        """Measure an item, if batches are limited by tokens.

        Parameters
        ----------
        item : In
            Input of the stage.

        Returns
        -------
        int
            Its length, or 0 without such a limit.
        """
        return 0 if self._max_tokens is None else len(cast(Sized, item))

    def _is_full(self, bucket: _Bucket[In, Out]) -> bool:
        """Tell whether more items would not make the next batch larger.

        Parameters
        ----------
        bucket : _Bucket[In, Out]
            Bucket the batch would come from.

        Returns
        -------
        bool
            Whether one of the limits is reached.
        """
        if len(bucket) >= self._config.max_batch_size:
            return True
        return self._max_tokens is not None and bucket.tokens >= self._max_tokens

    def _discard_cancelled(self, owner: RequestContext) -> None:
        """Remove the cancelled items of one request from every bucket.

        Parameters
        ----------
        owner : RequestContext
            Request whose items were cancelled.
        """
        for key, bucket in list(self._buckets.items()):
            bucket.discard_cancelled(owner)
            if not len(bucket):
                del self._buckets[key]

    async def _serve(self) -> None:
        """Form and run batches until cancelled."""
        while True:
            await self._wait_until_ready()
            async with self._slot.lock:
                # Choose again: while waiting for the slot, items may have
                # arrived or been cancelled.
                batch = self._take_batch()
                if batch:
                    await self._execute(batch)

    async def _wait_until_ready(self) -> None:
        """Sleep until a bucket is full or overdue, and the model can take it."""
        loop = asyncio.get_running_loop()
        while self._next_key() is None:
            self._wakeup.clear()
            timeout: float | None = None
            if self._buckets and self._ready_key(loop.time()) is None:
                timeout = max(0.0, min(map(self._deadline, self._candidates().values())) - loop.time())
            try:
                async with asyncio.timeout(timeout):
                    _ = await self._wakeup.wait()
            except TimeoutError:
                pass

    def _candidates(self) -> dict[Hashable, _Bucket[In, Out]]:
        """List the buckets the next batch may come from.

        Returns
        -------
        dict[Hashable, _Bucket[In, Out]]
            Buckets with items somebody waits for, or all buckets if there are
            none. A batch of background items alone would hold those up, even
            if they are only waiting for ``max_wait_ms``.
        """
        urgent = {key: bucket for key, bucket in self._buckets.items() if not bucket.is_background}
        return urgent or self._buckets

    def _deadline(self, bucket: _Bucket[In, Out]) -> float:
        """Compute when the oldest item of a bucket has waited long enough.

        Parameters
        ----------
        bucket : _Bucket[In, Out]
            Bucket that is not empty.

        Returns
        -------
        float
            Event loop time.
        """
        return bucket.oldest_enqueued_at() + self._config.max_wait_ms / 1000

    def _ready_key(self, now: float) -> tuple[Hashable] | None:
        """Choose the bucket the next batch should come from.

        Parameters
        ----------
        now : float
            Event loop time.

        Returns
        -------
        tuple[Hashable] | None
            The key, wrapped because ``None`` is itself a valid key. ``None``
            when every bucket should keep waiting.
        """
        if not self._buckets:
            return None
        candidates = self._candidates()
        deadline, key = min(
            ((self._deadline(bucket), key) for key, bucket in candidates.items()),
            key=lambda candidate: candidate[0],
        )
        if deadline <= now + _CLOCK_TOLERANCE_SECONDS:
            return (key,)
        for key, bucket in candidates.items():
            if self._is_full(bucket):
                return (key,)
        return None

    def _next_key(self) -> tuple[Hashable] | None:
        """Choose the bucket of a batch that can start now.

        Returns
        -------
        tuple[Hashable] | None
            The key as from :meth:`_ready_key`; ``None`` also when the model
            has no room for that batch yet.
        """
        ready = self._ready_key(asyncio.get_running_loop().time())
        if ready is None:
            self._slot.withdraw(self._name)
            return None
        bucket = self._buckets[ready[0]]
        limit = self._config.max_batch_size
        # A few long texts can be a full batch; it need not wait for more items.
        size = limit if self._is_full(bucket) else len(bucket)
        return ready if self._slot.has_room(self._name, size, bucket.oldest_enqueued_at(), limit) else None

    def _take_batch(self) -> list[_Pending[In, Out]]:
        """Remove the next batch from its bucket.

        Returns
        -------
        list[_Pending[In, Out]]
            Items with equal keys. Empty when nothing is ready any more.
        """
        ready = self._next_key()
        if ready is None:
            return []
        (key,) = ready
        bucket = self._buckets[key]
        batch = bucket.take(self._config.max_batch_size, self._max_tokens)
        if not len(bucket):
            del self._buckets[key]
        return batch

    async def _execute(self, batch: list[_Pending[In, Out]]) -> None:
        """Run a batch, or only start it if its results come later.

        Parameters
        ----------
        batch : list[_Pending[In, Out]]
            Items to run; not empty.
        """
        started_at = asyncio.get_running_loop().time()
        for pending in batch:
            pending.owner.has_reached_model = True
        items = [pending.item for pending in batch]
        try:
            try:
                outcome = await self._run_batch(items)
            except Exception as exc:
                outcomes = await self._split(items, exc)
            else:
                if callable(outcome):
                    # Noted before the lock is released, so that the next batch sees it.
                    running = _Running(self._name, len(batch), started_at)
                    self._slot.add(running)
                    task = asyncio.create_task(self._collect(batch, running, outcome))
                    self._collecting.add(task)
                    task.add_done_callback(self._collecting.discard)
                    return
                outcomes = self._check_count(items, outcome)
        except asyncio.CancelledError:
            self._fail_stopped(batch)
            raise
        self._resolve(batch, outcomes, started_at)

    async def _collect(
        self,
        batch: list[_Pending[In, Out]],
        running: _Running,
        wait: Callable[[], Awaitable[Sequence[Out]]],
    ) -> None:
        """Wait for the results of a batch that has started.

        Parameters
        ----------
        batch : list[_Pending[In, Out]]
            Its items.
        running : _Running
            Its record in the slot.
        wait : Callable[[], Awaitable[Sequence[Out]]]
            Function to await for the outputs.
        """
        items = [pending.item for pending in batch]
        try:
            try:
                outputs = await wait()
            except Exception as exc:
                self._slot.remove(running)
                async with self._slot.lock:
                    outcomes = await self._split(items, exc)
            else:
                self._slot.remove(running)
                outcomes = self._check_count(items, outputs)
        except asyncio.CancelledError:
            self._fail_stopped(batch)
            raise
        self._resolve(batch, outcomes, running.started_at)

    def _resolve(self, batch: list[_Pending[In, Out]], outcomes: list[Out | _Failure], started_at: float) -> None:
        """Give each item of a finished batch its own outcome.

        Parameters
        ----------
        batch : list[_Pending[In, Out]]
            Items that ran together.
        outcomes : list[Out | _Failure]
            One outcome per item, in order.
        started_at : float
            Event loop time at which the batch started.
        """
        # Timings before futures: a resolved request may read them at once.
        self._record_timings(batch, started_at, asyncio.get_running_loop().time())
        for pending, outcome in zip(batch, outcomes, strict=True):
            if pending.future.done():
                continue
            if isinstance(outcome, _Failure):
                pending.future.set_exception(outcome.error)
            else:
                pending.future.set_result(outcome)

    async def _run_or_split(self, items: list[In]) -> list[Out | _Failure]:
        """Run items together to the end, or in halves when the batch fails.

        Parameters
        ----------
        items : list[In]
            Items to run; not empty.

        Returns
        -------
        list[Out | _Failure]
            One outcome per item, in order.
        """
        try:
            outcome = await self._run_batch(items)
            outputs = await outcome() if callable(outcome) else outcome
        except Exception as exc:
            return await self._split(items, exc)
        return self._check_count(items, outputs)

    async def _split(self, items: list[In], exc: Exception) -> list[Out | _Failure]:
        """Run the halves of a batch that failed.

        One bad item in a batch of 32 costs about 10 extra calls. A stage that
        fails on everything costs twice the batch size.

        Parameters
        ----------
        items : list[In]
            Items of the batch; not empty.
        exc : Exception
            Why it failed.

        Returns
        -------
        list[Out | _Failure]
            One outcome per item, in order.
        """
        if len(items) == 1:
            return [_Failure(self._translate(exc))]
        _logger.warning("batch_split", stage=self._name, batch_size=len(items), error=type(exc).__name__)
        middle = len(items) // 2
        return [*await self._run_or_split(items[:middle]), *await self._run_or_split(items[middle:])]

    def _check_count(self, items: list[In], outputs: Sequence[Out]) -> list[Out | _Failure]:
        """Make sure that every item has an output.

        Parameters
        ----------
        items : list[In]
            Items of the batch.
        outputs : Sequence[Out]
            What the stage returned.

        Returns
        -------
        list[Out | _Failure]
            The outputs, or a failure for every item if their number is wrong.
        """
        if len(outputs) != len(items):
            # A bug in the stage, not a bad item, so splitting would not help.
            reason = f"it returned {len(outputs)} outputs for {len(items)} items; return exactly one per item."
            return [_Failure(StageError(self._name, reason)) for _ in items]
        return list(outputs)

    def _translate(self, exc: Exception) -> Exception:
        """Turn an exception from model code into one callers can handle.

        Parameters
        ----------
        exc : Exception
            What the stage raised for a single item.

        Returns
        -------
        Exception
            `exc` itself if it blames the input, otherwise a
            :class:`StageError` caused by it. The message names only the
            exception type, because its text may quote the input.
        """
        if isinstance(exc, InvalidInputError):
            return exc
        error = StageError(self._name, type(exc).__name__)
        error.__cause__ = exc
        return error

    def _record_timings(self, batch: list[_Pending[In, Out]], started_at: float, ended_at: float) -> None:
        """Add a finished batch to the timings of every request in it.

        Parameters
        ----------
        batch : list[_Pending[In, Out]]
            Items that ran together.
        started_at : float
            Event loop time at which the batch started.
        ended_at : float
            Event loop time at which its results were there.
        """
        infer_seconds = ended_at - started_at
        seen: set[RequestContext] = set()
        for pending in batch:
            timing = pending.owner.stages.setdefault(self._name, StageTiming())
            timing.items += 1
            timing.queue_seconds = max(timing.queue_seconds, started_at - pending.enqueued_at)
            if pending.owner not in seen:
                seen.add(pending.owner)
                timing.batches += 1
                timing.largest_batch = max(timing.largest_batch, len(batch))
                timing.infer_seconds += infer_seconds
                if pending.owner.steps is not None:
                    self._note_steps(pending.owner, batch, started_at, ended_at)
        busy_seconds = self._slot.count_busy(started_at, ended_at)
        if self._on_batch is not None:
            queue_seconds = [started_at - pending.enqueued_at for pending in batch]
            self._on_batch(BatchReport(self._name, len(batch), busy_seconds, queue_seconds))
        _logger.debug(
            "batch_finished",
            stage=self._name,
            batch_size=len(batch),
            requests=len(seen),
            infer_ms=round(infer_seconds * 1000, 3),
        )

    def _note_steps(
        self, owner: RequestContext, batch: list[_Pending[In, Out]], started_at: float, ended_at: float
    ) -> None:
        """Note a batch in the record of a traced request.

        Parameters
        ----------
        owner : RequestContext
            Request with items in the batch.
        batch : list[_Pending[In, Out]]
            Items that ran together.
        started_at : float
            Event loop time at which the batch started.
        ended_at : float
            Event loop time at which it ended.
        """
        if owner.steps is None:
            return
        waits = [pending.enqueued_at for pending in batch if pending.owner is owner]
        owner.steps += (
            Step("queue", min(waits), started_at, self._name, len(waits)),
            Step("infer", started_at, ended_at, self._name, len(waits), len(batch)),
        )

    def _fail_stopped(self, batch: list[_Pending[In, Out]]) -> None:
        """Tell the owners of unfinished items that the engine stopped.

        Parameters
        ----------
        batch : list[_Pending[In, Out]]
            Items that will not run.
        """
        for pending in batch:
            if not pending.future.done():
                pending.future.set_exception(EngineStoppedError(f"Stage {self._name!r} stopped before the item ran."))
