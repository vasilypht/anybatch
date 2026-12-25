"""Background jobs: work that is sent now and collected later.

``Client.submit`` returns a :class:`Job` at once. To collect it in another
process, keep its ``id`` and pass it to ``Client.job``::

    submit() ──> Job.id ──> job(id) ──> Job.wait() ──> JobOutcome
"""

import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal
from urllib.parse import quote

from pydantic import JsonValue, ValidationError

from anybatch_client.errors import InvalidResponseError
from anybatch_client.results import Record, Result, Usage, parse_entry

type JobStatus = Literal["queued", "in_progress", "completed", "failed", "cancelled"]
"""The last three are final; ``failed`` means that every input failed."""

_FIRST_POLL_SECONDS = 0.5
_LONGEST_POLL_SECONDS = 10.0


class JobProgress(Record):
    """How far a job is.

    Attributes
    ----------
    total : int
        Number of inputs.
    completed : int
        Inputs with a result.
    failed : int
        Inputs with an error.
    """

    total: int
    completed: int
    failed: int


class InputFailure(Record):
    """Why one input of a job has no result.

    Attributes
    ----------
    message : str
        Explanation of the server.
    code : int
        Status an ordinary request would have got: 400 for a wrong input, 500
        if the model failed.
    """

    message: str
    code: int


@dataclass(frozen=True, slots=True)
class JobOutcome[ResultT: Result]:
    """What a finished job left.

    Attributes
    ----------
    status : JobStatus
        ``completed``, ``failed``, or ``cancelled``.
    results : Sequence[ResultT | None]
        One place for each input, in order; ``None`` if it failed or the job
        was cancelled before its turn.
    errors : dict[int, InputFailure]
        Failed inputs by their position.
    """

    status: JobStatus
    results: Sequence[ResultT | None]
    errors: dict[int, InputFailure]


class _JobBody(Record):
    """Answer of the server about a job.

    Attributes
    ----------
    id : str
        Id of the job.
    status : JobStatus
        Its status.
    progress : JobProgress
        How far it is.
    model : str
        Name of the model.
    finished : int | None
        Unix time of the end.
    data : list[dict[str, JsonValue]] | None
        Results; there once the job is finished.
    usage : Usage | None
        The same for what was consumed.
    """

    id: str
    status: JobStatus
    progress: JobProgress
    model: str
    finished: int | None
    data: list[dict[str, JsonValue]] | None = None
    usage: Usage | None = None


class _BaseJob[ResultT: Result]:
    """State common to both kinds of jobs.

    Parameters
    ----------
    content : bytes
        Answer of the server about the job.
    result_type : type[ResultT]
        Class of each result.
    """

    def __init__(self, content: bytes, result_type: type[ResultT]) -> None:
        self._result_type: type[ResultT] = result_type
        self._body: _JobBody = _parse_body(content)

    @property
    def id(self) -> str:
        """Id for ``Client.job`` and for the log of the server."""
        return self._body.id

    @property
    def status(self) -> JobStatus:
        """Status at the last call to the server."""
        return self._body.status

    @property
    def progress(self) -> JobProgress:
        """Progress at the last call to the server."""
        return self._body.progress

    @property
    def is_finished(self) -> bool:
        """Whether the status is final."""
        return self._body.finished is not None

    @property
    def _path(self) -> str:
        """Address of the job on the server."""
        return job_path(self.id)

    def _outcome(self) -> JobOutcome[ResultT]:
        """Read the results of a finished job.

        Returns
        -------
        JobOutcome[ResultT]
            Results and errors.

        Raises
        ------
        InvalidResponseError
            If the server sent something that is not a result.
        """
        results: list[ResultT | None] = [None] * self.progress.total
        errors: dict[int, InputFailure] = {}
        for entry in self._body.data or []:
            index = entry.get("index")
            if not isinstance(index, int) or not 0 <= index < len(results):
                raise InvalidResponseError(f"The job {self.id} has a result for an input that was not sent.")
            # Only a failed input has no other fields than these.
            if entry.keys() == {"index", "object", "error"}:
                errors[index] = _parse_failure(entry["error"])
            else:
                results[index] = parse_entry(entry, str(entry.get("object")), self._body.model, self._result_type)
        return JobOutcome(self.status, results, errors)


class Job[ResultT: Result](_BaseJob[ResultT]):
    """A background job of a ``Client``, which creates it.

    Parameters
    ----------
    content : bytes
        Answer of the server about the job.
    result_type : type[ResultT]
        Class of each result.
    request : Callable[[str, str], bytes]
        Calls the server with a method and a path.
    sleep : Callable[[float], None]
        Waits for some seconds.
    """

    def __init__(
        self,
        content: bytes,
        result_type: type[ResultT],
        request: Callable[[str, str], bytes],
        sleep: Callable[[float], None],
    ) -> None:
        super().__init__(content, result_type)
        self._request: Callable[[str, str], bytes] = request
        self._sleep: Callable[[float], None] = sleep

    def refresh(self) -> None:
        """Ask the server for the current status and progress."""
        self._body = _parse_body(self._request("GET", self._path))

    def cancel(self) -> None:
        """Stop the job; results that are ready stay available."""
        self._body = _parse_body(self._request("POST", f"{self._path}/cancel"))

    def wait(self, timeout: float | None = None) -> JobOutcome[ResultT]:
        """Wait until the job is finished, asking the server now and then.

        Parameters
        ----------
        timeout : float | None
            Most seconds to wait; ``None`` for no limit. The job goes on
            after a timeout.

        Returns
        -------
        JobOutcome[ResultT]
            Results and errors. A failed input does not raise.

        Raises
        ------
        TimeoutError
            If the job is not finished in time.
        """
        deadline = _deadline(timeout)
        delay = _FIRST_POLL_SECONDS
        while True:
            if not self.is_finished or self._body.data is None:
                self.refresh()
            if self.is_finished:
                return self._outcome()
            self._sleep(_next_wait(delay, deadline, self.id))
            delay = min(delay * 1.5, _LONGEST_POLL_SECONDS)


class AsyncJob[ResultT: Result](_BaseJob[ResultT]):
    """A background job of an ``AsyncClient``, which creates it.

    Parameters
    ----------
    content : bytes
        Answer of the server about the job.
    result_type : type[ResultT]
        Class of each result.
    request : Callable[[str, str], Awaitable[bytes]]
        Calls the server with a method and a path.
    sleep : Callable[[float], Awaitable[None]]
        Waits for some seconds.
    """

    def __init__(
        self,
        content: bytes,
        result_type: type[ResultT],
        request: Callable[[str, str], Awaitable[bytes]],
        sleep: Callable[[float], Awaitable[None]],
    ) -> None:
        super().__init__(content, result_type)
        self._request: Callable[[str, str], Awaitable[bytes]] = request
        self._sleep: Callable[[float], Awaitable[None]] = sleep

    async def refresh(self) -> None:
        """Ask the server for the current status and progress."""
        self._body = _parse_body(await self._request("GET", self._path))

    async def cancel(self) -> None:
        """Stop the job; results that are ready stay available."""
        self._body = _parse_body(await self._request("POST", f"{self._path}/cancel"))

    async def wait(self, timeout: float | None = None) -> JobOutcome[ResultT]:
        """Wait until the job is finished, asking the server now and then.

        Parameters
        ----------
        timeout : float | None
            Most seconds to wait; ``None`` for no limit. The job goes on
            after a timeout.

        Returns
        -------
        JobOutcome[ResultT]
            Results and errors. A failed input does not raise.

        Raises
        ------
        TimeoutError
            If the job is not finished in time.
        """
        deadline = _deadline(timeout)
        delay = _FIRST_POLL_SECONDS
        while True:
            if not self.is_finished or self._body.data is None:
                await self.refresh()
            if self.is_finished:
                return self._outcome()
            await self._sleep(_next_wait(delay, deadline, self.id))
            delay = min(delay * 1.5, _LONGEST_POLL_SECONDS)


def job_path(job_id: str) -> str:
    """Build the address of a job.

    Parameters
    ----------
    job_id : str
        Id of the job.

    Returns
    -------
    str
        Path below the address of the server.
    """
    return f"/v1/jobs/{quote(job_id, safe='')}"


def _parse_body(content: bytes) -> _JobBody:
    """Read an answer about a job.

    Parameters
    ----------
    content : bytes
        Body of the response.

    Returns
    -------
    _JobBody
        State of the job.

    Raises
    ------
    InvalidResponseError
        If the body has another shape.
    """
    try:
        return _JobBody.model_validate_json(content)
    except ValidationError as exc:
        raise InvalidResponseError("The answer does not describe a background job.") from exc


def _parse_failure(error: JsonValue) -> InputFailure:
    """Read the error of one input.

    Parameters
    ----------
    error : JsonValue
        Its ``error`` object.

    Returns
    -------
    InputFailure
        Explanation and status.

    Raises
    ------
    InvalidResponseError
        If it has another shape.
    """
    try:
        return InputFailure.model_validate(error)
    except ValidationError as exc:
        raise InvalidResponseError("The answer does not explain why an input failed.") from exc


def _deadline(timeout: float | None) -> float | None:
    """Turn a time limit into a moment.

    Parameters
    ----------
    timeout : float | None
        Seconds from now.

    Returns
    -------
    float | None
        Monotonic time, or ``None`` for no limit.
    """
    return None if timeout is None else time.monotonic() + timeout


def _next_wait(delay: float, deadline: float | None, job_id: str) -> float:
    """Shorten a pause so that it ends by the deadline.

    Parameters
    ----------
    delay : float
        Pause in seconds.
    deadline : float | None
        Monotonic time.
    job_id : str
        Named in the error.

    Returns
    -------
    float
        Seconds to wait.

    Raises
    ------
    TimeoutError
        If the deadline has passed.
    """
    if deadline is None:
        return delay
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError(f"The job {job_id} is not finished yet; it goes on, so you can wait again.")
    return min(delay, left)
