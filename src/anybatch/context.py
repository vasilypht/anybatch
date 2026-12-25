"""Per-request state that follows a request through its stages.

The engine puts a :class:`RequestContext` into a context variable before it
calls ``Model.run``. Batched stages read it from there, so model code never
passes request ids around, and tasks that ``run`` spawns inherit it.
"""

from contextvars import ContextVar
from dataclasses import dataclass, field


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
    decode_seconds : float
        Total time spent decoding the request's inputs, e.g. JPEG files.
    has_reached_model : bool
        Whether any item of the request has been in a batch that started.
        Until then the request counts as waiting in the metrics.
    is_background : bool
        Whether nobody waits for the answer right now. Items of other requests
        go to the model first, and such a request has no time limit.
    tokens : int | None
        Tokens the model read, reported with ``Model.count_tokens``; ``None``
        if it reported none.
    """

    request_id: str
    stages: dict[str, StageTiming] = field(default_factory=dict)
    decode_seconds: float = 0.0
    has_reached_model: bool = False
    is_background: bool = False
    tokens: int | None = None


current_request: ContextVar[RequestContext | None] = ContextVar("anybatch_current_request", default=None)
