"""Errors of the client, all derived from ``ClientError``.

::

    ClientError
      APIConnectionError       no answer: wrong address, server down
        APITimeoutError        no answer in time
      InvalidResponseError     an answer that is not what the method expects
      APIStatusError           the server answered with an error
        BadRequestError        400 and other 4xx   fix the request
        AuthenticationError    401                 check the API key
        PermissionDeniedError  403                 the key may not do this
        NotFoundError          404                 another task or model is served
        OverloadedError        429                 retry later
        ServerError            5xx                 the model or the server failed

A file that cannot be read raises the usual ``OSError``.
"""

from typing import override


class ClientError(Exception):
    """Base class of every error the client raises on purpose."""


class APIConnectionError(ClientError):
    """The server could not be reached, or the connection broke."""


class APITimeoutError(APIConnectionError):
    """The server did not answer within the client's ``timeout``."""


class InvalidResponseError(ClientError):
    """The server answered with something the called method cannot read."""


class APIStatusError(ClientError):
    """The server answered with an error status.

    Parameters
    ----------
    status : int
        HTTP status.
    message : str
        Explanation of the server.

    Attributes
    ----------
    status : int
        HTTP status.
    message : str
        Explanation of the server.
    retry_after : str | None
        The ``Retry-After`` header of the answer, if it had one.
    """

    def __init__(self, status: int, message: str) -> None:
        super().__init__(status, message)
        self.status: int = status
        self.message: str = message
        self.retry_after: str | None = None

    @override
    def __str__(self) -> str:
        """Show the explanation and the status.

        Returns
        -------
        str
            Text for a traceback or a log.
        """
        return f"{self.message} (HTTP {self.status})"


class BadRequestError(APIStatusError):
    """The input or a parameter is wrong, or the request is too large."""


class AuthenticationError(APIStatusError):
    """The API key is missing or wrong."""


class PermissionDeniedError(APIStatusError):
    """The API key is valid but does not allow this request."""


class NotFoundError(APIStatusError):
    """The server runs a model with another task."""


class OverloadedError(APIStatusError):
    """The server's queue stayed full through all retries."""


class ServerError(APIStatusError):
    """The model failed, or the server is stopping or timed out (504)."""


_BY_STATUS: dict[int, type[APIStatusError]] = {
    401: AuthenticationError,
    403: PermissionDeniedError,
    404: NotFoundError,
    429: OverloadedError,
}


def status_error(status: int, message: str) -> APIStatusError:
    """Create the error that fits a status.

    Parameters
    ----------
    status : int
        HTTP status other than 200.
    message : str
        Explanation of the server.

    Returns
    -------
    APIStatusError
        Error to raise.

    Examples
    --------
    >>> status_error(429, "The queue is full.")
    OverloadedError(429, 'The queue is full.')
    """
    if status in _BY_STATUS:
        kind = _BY_STATUS[status]
    elif status >= 500:
        kind = ServerError
    elif status >= 400:
        kind = BadRequestError
    else:
        # A redirect: the address is that of something else.
        kind = APIStatusError
    return kind(status, message)
