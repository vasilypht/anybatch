"""Exceptions that callers of the engine can handle.

Each class stands for a different caller action, so the HTTP server can map
them to status codes without inspecting messages::

    InvalidInputError    400   fix the request
    OverloadedError      429   retry later
    RequestTimeoutError  504   retry, or raise the timeout
    EngineStoppedError   503   the service is going away
    ModelUnavailableError 503  retry later: a server it calls is down
    StageError           500   the model itself failed
"""


class AnyBatchError(Exception):
    """Base class of every error raised on purpose by anybatch."""


class InvalidInputError(AnyBatchError):
    """The request is wrong: an unreadable input or an invalid parameter.

    Model code may raise it too, from ``run`` or from a batched stage. It
    reaches only the request whose item caused it.
    """


class OverloadedError(AnyBatchError):
    """The engine already holds the maximum number of unfinished requests."""


class RequestTimeoutError(AnyBatchError):
    """The request did not finish within the engine's time limit."""


class EngineStoppedError(AnyBatchError):
    """The engine is not running: not started yet, stopping, or stopped."""


class ModelUnavailableError(AnyBatchError):
    """Another server that the model calls with ``ab.remote`` cannot be reached or is stopping."""


class StageError(AnyBatchError):
    """A batched stage failed on an item; ``__cause__`` holds the original error.

    Parameters
    ----------
    stage : str
        Name of the batched method that failed.
    reason : str
        What went wrong, without the item's content.

    Attributes
    ----------
    stage : str
        Name of the batched method that failed.
    """

    def __init__(self, stage: str, reason: str) -> None:
        super().__init__(f"Stage {stage!r} failed: {reason}")
        self.stage: str = stage
