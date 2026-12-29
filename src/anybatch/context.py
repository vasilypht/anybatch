"""Per-request state that follows a request through its stages.

The engine puts a :class:`RequestContext` into a context variable before it
calls ``Model.run``. Batched stages read it from there, so model code never
passes request ids around, and tasks that ``run`` spawns inherit it.
"""

from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal, NamedTuple


@dataclass(slots=True)
class StageTiming:
    """What one request spent in one stage, over all its batches.

    Attributes
    ----------
    items : int
        Items the request sent through the stage, e.g. the number of text lines.
    batches : int
        Batches those items were spread over.
    largest_batch : int
        Size of the largest of those batches, counting other requests' items.
        A value of 1 under load means batching is not working.
    queue_seconds : float
        Longest wait of a single item before its batch started.
    infer_seconds : float
        Total run time of the batches the request took part in. A batch is
        counted in full for every request in it, so do not sum this value
        over requests.
    """

    items: int = 0
    batches: int = 0
    largest_batch: int = 0
    queue_seconds: float = 0.0
    infer_seconds: float = 0.0


@dataclass(slots=True)
class RemoteTiming:
    """What one request spent on calls of a model on another server.

    Attributes
    ----------
    calls : int
        Calls made.
    seconds : float
        Time during which at least one call was unfinished, so calls made at
        the same time count once. Waiting for a free slot and the network are
        part of it.
    """

    calls: int = 0
    seconds: float = 0.0
    _active: int = 0
    _since: float = 0.0

    def begin(self, now: float) -> None:
        """Note the start of a call.

        Parameters
        ----------
        now : float
            Time on a monotonic clock.
        """
        if not self._active:
            self._since = now
        self._active += 1
        self.calls += 1

    def end(self, now: float) -> None:
        """Note the end of a call, successful or not.

        Parameters
        ----------
        now : float
            Time on the same clock.
        """
        self._active -= 1
        if not self._active:
            self.seconds += now - self._since


class Step(NamedTuple):
    """One stretch of time in the life of a request, for tracing.

    Attributes
    ----------
    kind : Literal["decode", "queue", "infer"]
        Decoding of an input, the wait for a batch, or the batch itself.
    started_at : float
        Start on the clock of the event loop, ``time.monotonic()``.
    ended_at : float
        End on the same clock.
    stage : str | None
        Name of the batched stage; ``None`` for decoding.
    items : int
        The request's items in that batch; 1 for decoding.
    batch_size : int | None
        All items in it, those of other requests included; only for ``infer``.
    """

    kind: Literal["decode", "queue", "infer"]
    started_at: float
    ended_at: float
    stage: str | None = None
    items: int = 1
    batch_size: int | None = None


@dataclass(eq=False, slots=True)
class RequestContext:
    """Identity and timings of one request.

    Compared by identity: two requests that carry the same client-supplied id
    must still get separate shares of a batch.

    Attributes
    ----------
    request_id : str
        Id used in logs and returned to the client.
    stages : dict[str, StageTiming]
        Timings by stage name; a stage the request never used is absent.
    remotes : dict[str, RemoteTiming]
        The same for models on other servers, by attribute.
    decode_seconds : float
        Total time spent decoding the request's inputs, e.g. JPEG files.
    has_reached_model : bool
        Whether any item of the request has been in a batch that started,
        or has been sent to a model on another server.
        Until then the request counts as waiting in the metrics.
    is_background : bool
        Whether nobody waits for the answer right now. Items of other requests
        go to the model first, and such a request has no time limit.
    tokens : int | None
        Tokens the model read, reported with ``Model.count_tokens``; ``None``
        if it reported none.
    steps : list[Step] | None
        Every step of the request, in the order they ended; ``None`` if the
        request is not traced, and then nothing is noted. A step that a
        timeout or a disconnect interrupts is missing.
    """

    request_id: str
    stages: dict[str, StageTiming] = field(default_factory=dict)
    remotes: dict[str, RemoteTiming] = field(default_factory=dict)
    decode_seconds: float = 0.0
    has_reached_model: bool = False
    is_background: bool = False
    tokens: int | None = None
    steps: list[Step] | None = None


current_request: ContextVar[RequestContext | None] = ContextVar("anybatch_current_request", default=None)
