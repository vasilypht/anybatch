"""The HTTP protocol without the network: shared by both clients."""

import json
import math
import random
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticSerializationError, to_json

from anybatch_client.errors import APIStatusError, status_error

type FileInput = str | PathLike[str] | bytes
"""A file: its path, or its content."""

is_retry_owned: ContextVar[bool] = ContextVar("is_retry_owned", default=False)
"""Set while a pipeline step with ``retries`` of its own runs.

The clients then raise at once instead of repeating a request: with both
layers active, 3 retries of the step and 2 of the client would send 12
requests to a server that is already overloaded.
"""

_RESERVED_PARAMS = frozenset({"model", "input", "file", "background"})
_RETRIED_STATUSES = frozenset({429, 503})
_FIRST_DELAY_SECONDS = 0.5
_LONGEST_DELAY_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class Payload:
    """Body of an inference request, in one of the two forms the API accepts.

    Attributes
    ----------
    content : bytes | None
        JSON body, or ``None`` for a form.
    files : list[tuple[str, tuple[str, bytes]]]
        Files of the form.
    fields : dict[str, str]
        Other fields of the form.
    headers : dict[str, str]
        Headers that describe the body; empty for a form, whose header the
        HTTP client writes.
    """

    content: bytes | None
    files: list[tuple[str, tuple[str, bytes]]]
    fields: dict[str, str]
    headers: dict[str, str]


class _ErrorDetails(BaseModel):
    """Part of an error body that the client shows.

    Attributes
    ----------
    message : str
        Explanation.
    """

    message: str


class _ErrorBody(BaseModel):
    """Body of an error response.

    Attributes
    ----------
    error : _ErrorDetails
        The error.
    """

    error: _ErrorDetails


def check_url(url: str) -> str:
    """Check the address of a server.

    Parameters
    ----------
    url : str
        Such as ``http://localhost:8000``; a path before ``/v1`` is allowed.

    Returns
    -------
    str
        The address without a trailing slash.

    Raises
    ------
    ValueError
        If it is not an HTTP address.

    Examples
    --------
    >>> check_url("http://localhost:8000/")
    'http://localhost:8000'
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError(f"The address must look like http://host:port, got {url!r}.")
    return url.rstrip("/")


def as_files(inputs: Sequence[FileInput]) -> list[Path | bytes]:
    """Read strings as paths, for tasks whose input is always a file.

    Parameters
    ----------
    inputs : Sequence[FileInput]
        Paths and contents.

    Returns
    -------
    list[Path | bytes]
        The same files, with every path as a ``Path``.

    Raises
    ------
    TypeError
        If `inputs` is a single file.
    """
    _reject_single(inputs)
    return [item if isinstance(item, bytes) else Path(item) for item in inputs]


def build_payload(inputs: Sequence[object], params: Mapping[str, object], is_background: bool = False) -> Payload:
    """Encode a request; reads the files, so it blocks.

    Parameters
    ----------
    inputs : Sequence[object]
        Files as path objects or ``bytes``, or any values JSON can carry,
        NumPy arrays included.
    params : Mapping[str, object]
        Parameters of the model; ``None`` stands for the server's default.
    is_background : bool
        Whether to ask for a background job.

    Returns
    -------
    Payload
        A form if the inputs are files, otherwise JSON.

    Raises
    ------
    TypeError
        If `inputs` is a single value, mixes files with other values, or
        holds something JSON cannot carry.
    ValueError
        If there are no inputs, or a parameter has a reserved name.

    Examples
    --------
    >>> build_payload([[5.1, 3.5]], {"top_k": 1, "note": None}).content
    b'{"top_k":1,"input":[[5.1,3.5]]}'
    >>> build_payload([b"..."], {"classes": [0, 2]}).fields
    {'classes': '[0, 2]'}
    """
    _reject_single(inputs)
    if not inputs:
        raise ValueError("There is nothing to send: the list of inputs is empty.")
    reserved = _RESERVED_PARAMS & params.keys()
    if reserved:
        raise ValueError(f"The API reserves these names, so they cannot be parameters: {sorted(reserved)}.")
    given = {name: value for name, value in params.items() if value is not None}
    if is_background:
        given["background"] = True
    # The name of a file is not sent: the server does not need it, and it may
    # say something about the user.
    files = [("file", ("file", content)) for content in map(_read_file, inputs) if content is not None]
    if not files:
        # A list even for one input: a bare [1, 2] could be one row or two
        # numbers, depending on the model.
        try:
            body = to_json({**given, "input": list(inputs)}, fallback=_to_plain)
        except PydanticSerializationError as exc:
            raise TypeError(str(exc)) from exc
        return Payload(body, [], {}, {"Content-Type": "application/json"})
    if len(files) != len(inputs):
        raise TypeError("One request cannot mix files with other inputs; is a path given as a string? Use Path.")
    return Payload(None, files, {name: _form_value(value) for name, value in given.items()}, {})


def response_error(status: int, content: bytes, path: str, retry_after: str | None = None) -> APIStatusError:
    """Read an error response.

    Parameters
    ----------
    status : int
        HTTP status.
    content : bytes
        Body; anything, if a proxy answered instead of the server.
    path : str
        Path that was called.
    retry_after : str | None
        The ``Retry-After`` header, for a caller that repeats the request.

    Returns
    -------
    APIStatusError
        Error to raise.

    Examples
    --------
    >>> response_error(502, b"<html>", "/v1/ocr")
    ServerError(502, 'The server gave no explanation.')
    """
    try:
        message = _ErrorBody.model_validate_json(content).error.message
    except ValidationError:
        message = "The server gave no explanation."
    if status == 404 and message == "Not Found":
        message = f"The server has no {path}; models() shows the task of its model."
    error = status_error(status, message)
    error.retry_after = retry_after
    return error


def is_retried(status: int) -> bool:
    """Tell whether an error passes by itself.

    A 504 is not retried: the request already took as long as the server
    allows, and a repeat would add to the load that caused it.

    Parameters
    ----------
    status : int
        HTTP status.

    Returns
    -------
    bool
        True if the server refused the request before running it.
    """
    return status in _RETRIED_STATUSES


def retry_delay(attempt: int, retry_after: str | None) -> float:
    """Choose how long to wait before a retry.

    Parameters
    ----------
    attempt : int
        Number of retries made so far.
    retry_after : str | None
        The ``Retry-After`` header; a date is ignored.

    Returns
    -------
    float
        Seconds. A random part is added, so that clients rejected together do
        not return together.
    """
    delay = _FIRST_DELAY_SECONDS * 2**attempt
    try:
        asked = float(retry_after or "")
    except ValueError:
        asked = 0.0
    if math.isfinite(asked):
        delay = max(delay, asked)
    return min(delay, _LONGEST_DELAY_SECONDS) * random.uniform(1, 1.5)


def _reject_single(inputs: object) -> None:
    """Refuse a string or ``bytes`` in place of a list.

    Both are sequences too, and would be sent letter by letter.

    Parameters
    ----------
    inputs : object
        What the caller passed as a list.

    Raises
    ------
    TypeError
        If it is a single input.
    """
    if isinstance(inputs, (str, bytes)):
        raise TypeError("Pass a list of inputs, or call the method without _many for a single one.")


def _read_file(value: object) -> bytes | None:
    """Get the content of an input that is a file.

    Parameters
    ----------
    value : object
        One input.

    Returns
    -------
    bytes | None
        The content, or ``None`` if the input is not a file.
    """
    if isinstance(value, bytes):
        return value
    return Path(value).read_bytes() if isinstance(value, PathLike) else None


def _form_value(value: object) -> str:
    """Write a parameter as text, the way the server reads forms.

    Parameters
    ----------
    value : object
        Value of the parameter.

    Returns
    -------
    str
        Strings as they are, everything else as JSON.
    """
    if isinstance(value, str):
        return value
    return json.dumps(value, default=_to_plain)


def _to_plain(value: object) -> object:
    """Convert a value that JSON does not know.

    Parameters
    ----------
    value : object
        NumPy array or scalar, or a tensor.

    Returns
    -------
    object
        Lists and numbers.

    Raises
    ------
    TypeError
        If the value has no ``tolist`` method.
    """
    to_list = getattr(value, "tolist", None)
    if not callable(to_list):
        raise TypeError(
            f"Cannot send a value of type {type(value).__name__}; use numbers, strings, lists, dicts, or arrays."
        )
    return to_list()
