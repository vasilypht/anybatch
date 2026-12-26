"""Pipelines of several models; see ``Pipeline`` for how they are built.

``_pipeline_graph`` describes and checks a pipeline, ``_pipeline_run`` runs it;
both know nothing about anybatch, so that they can move to a package of their
own. Here is only how they work together with the clients: which errors
are worth a repeat, and whose retries count.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import override

from anybatch_client import _pipeline_run
from anybatch_client._pipeline_graph import Branch, Chain, Component, PipelineError
from anybatch_client._pipeline_run import Callback, Event, Outcome, StepError
from anybatch_client._protocol import is_retry_owned, retry_delay
from anybatch_client.errors import APIConnectionError, APIStatusError, OverloadedError, ServerError

__all__ = [
    "Branch",
    "Callback",
    "Chain",
    "Component",
    "Event",
    "Outcome",
    "Pipeline",
    "PipelineError",
    "StepError",
]

_GATEWAY_TIMEOUT = 504


class Pipeline(_pipeline_run.Pipeline):
    """Runs a chain of components, which may call models with the clients.

    ``retries`` of a component replace those of the clients inside it: 3 mean
    at most 4 requests, each one reported to ``on_retry``.

    Examples
    --------
    ::

        find = Detect(yolo, out="boxes", retries=3)
        crop = Crop(out="crops")
        read = Read(ocr, each="crops", out="texts")
        whole = Read(ocr, inputs={"image": "photo"}, out="text")

        flow = Pipeline(find >> Branch(has_boxes, yes=crop >> read, no=whole), concurrency=32)

        async for outcome in flow.stream(paths):
            print(outcome.all(read) or outcome.get(whole))
    """

    @override
    def _is_passing(self, error: Exception) -> bool:
        """Tell whether a repeat may help.

        Parameters
        ----------
        error : Exception
            What the component raised.

        Returns
        -------
        bool
            False for a wrong request or a bug, and for status 504: the server
            already spent its whole time limit on it.
        """
        if isinstance(error, APIStatusError) and error.status == _GATEWAY_TIMEOUT:
            return False
        return isinstance(error, (APIConnectionError, OverloadedError, ServerError)) or super()._is_passing(error)

    @override
    def _retry_delay(self, attempt: int, error: Exception) -> float:
        """Choose how long to wait before a retry.

        Parameters
        ----------
        attempt : int
            Number of retries made so far.
        error : Exception
            What went wrong.

        Returns
        -------
        float
            Seconds; at least what the server asked for in ``Retry-After``.
        """
        return retry_delay(attempt, error.retry_after if isinstance(error, APIStatusError) else None)

    @override
    @contextmanager
    def _own_retries(self) -> Generator[None, None, None]:
        """Turn off the retries of the clients for one attempt.

        Yields
        ------
        None
            While they are off.
        """
        token = is_retry_owned.set(True)
        try:
            yield
        finally:
            is_retry_owned.reset(token)
