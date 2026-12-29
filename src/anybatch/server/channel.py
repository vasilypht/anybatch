"""Calls between the engine process and the API servers, over a socket.

Both ends can call each other, and calls overlap: a slow one does not hold up
the next. A frame is a length and a pickled list of messages::

    8 bytes, big-endian length │ pickle of [(kind, call id, content), ...]

    CALL     id, (method, arguments)     run a method of the other end
    CANCEL   id, None                    nobody waits for that call any more
    RESULT   id, value                   the call returned
    FAILURE  id, Failure                 the call raised

Messages sent within one step of the event loop share a frame, because a batch
finishes many requests at once and every write is a system call.

Pickle runs code when it is read, so the socket must join only processes that
trust each other: here a socket pair between a server and its own children.
"""

import asyncio
import pickle
import socket
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from itertools import count
from typing import cast

from anybatch.errors import (
    EngineStoppedError,
    InvalidInputError,
    ModelUnavailableError,
    OverloadedError,
    RequestTimeoutError,
)
from anybatch.server.jobs import JobStoreFullError, JobStoreUnavailableError
from anybatch.server.logs import ReportedError, format_exception

_HEADER_BYTES = 8
# What asyncio reads ahead. Larger frames arrive all the same, in more steps.
_READ_AHEAD = 4 * 1024 * 1024
# The errors that callers tell apart; subclasses arrive as these.
_KNOWN_ERRORS: tuple[type[Exception], ...] = (
    InvalidInputError,
    OverloadedError,
    RequestTimeoutError,
    EngineStoppedError,
    ModelUnavailableError,
    JobStoreFullError,
    JobStoreUnavailableError,
)

type Handler = Callable[..., Awaitable[object]]


class _Kind(IntEnum):
    """What a message means; see the module docstring."""

    CALL = 0
    CANCEL = 1
    RESULT = 2
    FAILURE = 3


type _Message = tuple[_Kind, int, object]


@dataclass(frozen=True, slots=True)
class Failure:
    """An exception as plain data.

    The exception itself may not survive pickling, and its class may come from
    a library that the other process does not import.

    Attributes
    ----------
    kind : str
        Name of an error that callers tell apart, or of any other class.
    text : str
        Its message if it is one of those, which are written for clients.
        Otherwise the rendered stack, for the log.
    """

    kind: str
    text: str

    @classmethod
    def of(cls, error: Exception, *, with_messages: bool) -> "Failure":
        """Describe an exception.

        Parameters
        ----------
        error : Exception
            The exception.
        with_messages : bool
            Whether the stack of an unexpected error includes the messages,
            which may quote a client's input.

        Returns
        -------
        Failure
            Its description.
        """
        for known in _KNOWN_ERRORS:
            if isinstance(error, known):
                return cls(known.__name__, str(error))
        return cls(type(error).__name__, format_exception(error, with_messages=with_messages))

    def to_error(self) -> Exception:
        """Turn the description back into an exception.

        Returns
        -------
        Exception
            An error of the same class if callers tell it apart, otherwise a
            :class:`ReportedError` with the stack of the other process.
        """
        for known in _KNOWN_ERRORS:
            if known.__name__ == self.kind:
                return known(self.text)
        return ReportedError(self.kind, self.text)


class ChannelClosedError(EngineStoppedError):
    """The other process has closed its end, or is gone."""


class Channel:
    """One end of the connection between two processes.

    Parameters
    ----------
    handlers : Mapping[str, Handler]
        Methods that the other end may call, by name. They run as tasks and
        are cancelled when the caller stops waiting or disappears.
    with_messages : bool
        Whether unexpected errors are reported with their messages; see
        :class:`Failure`.
    """

    def __init__(self, handlers: Mapping[str, Handler], *, with_messages: bool = False) -> None:
        self._handlers: Mapping[str, Handler] = handlers
        self._with_messages: bool = with_messages
        self._ids = count()
        self._waiting: dict[int, asyncio.Future[object]] = {}
        self._serving: dict[int, asyncio.Task[None]] = {}
        self._outbox: list[_Message] = []
        self._writer: asyncio.StreamWriter | None = None
        self._reading: asyncio.Task[None] | None = None
        self._closed: asyncio.Event = asyncio.Event()

    @property
    def is_open(self) -> bool:
        """Whether calls can be made."""
        return self._writer is not None and not self._closed.is_set()

    async def open(self, connection: socket.socket) -> None:
        """Begin to read and answer messages.

        Parameters
        ----------
        connection : socket.socket
            Connected stream socket; the channel closes it.
        """
        reader, self._writer = await asyncio.open_connection(sock=connection, limit=_READ_AHEAD)
        self._reading = asyncio.create_task(self._read(reader))

    async def wait_closed(self) -> None:
        """Return once either end has closed the connection."""
        _ = await self._closed.wait()

    async def close(self) -> None:
        """Send what is queued, then disconnect; safe to call twice.

        Unfinished calls of both ends fail or are cancelled.
        """
        if self._writer is None or self._reading is None:
            return
        self._flush()
        self._writer.close()
        _ = self._reading.cancel()
        _ = await asyncio.gather(self._reading, return_exceptions=True)
        self._disconnect()
        _ = await asyncio.gather(*self._serving.values(), return_exceptions=True)

    async def call(self, method: str, *arguments: object) -> object:
        """Run a method of the other end. Cancelling the call cancels it there.

        Parameters
        ----------
        method : str
            Name of one of its handlers.
        *arguments : object
            Arguments that can be pickled.

        Returns
        -------
        object
            What the method returned.

        Raises
        ------
        ChannelClosedError
            If the other end is gone, now or before it answers.
        Exception
            What the method raised; see :meth:`Failure.to_error`.
        """
        if not self.is_open:
            raise ChannelClosedError("The engine is stopped.")
        call_id = next(self._ids)
        answer: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        self._waiting[call_id] = answer
        self._send(_Kind.CALL, call_id, (method, arguments))
        try:
            return await answer
        except asyncio.CancelledError:
            self._send(_Kind.CANCEL, call_id, None)
            raise
        finally:
            _ = self._waiting.pop(call_id, None)

    def _send(self, kind: _Kind, call_id: int, content: object) -> None:
        """Queue a message for the next frame.

        Nothing waits for the socket to drain: the memory is bounded by the
        limits on requests, and a message holds little more than its request
        did already.

        Parameters
        ----------
        kind : _Kind
            Meaning of the message.
        call_id : int
            Call it belongs to, numbered by the caller.
        content : object
            Its content; must be possible to pickle.
        """
        if not self._outbox:
            _ = asyncio.get_running_loop().call_soon(self._flush)
        self._outbox.append((kind, call_id, content))

    def _flush(self) -> None:
        """Write the queued messages as one frame."""
        messages, self._outbox = self._outbox, []
        if not messages or not self.is_open or self._writer is None:
            return
        try:
            frame = _encode(messages)
        except Exception:
            # One message must not take the others along: nobody would answer them.
            frame = _encode([self._replace_unsendable(message) for message in messages])
        self._writer.write(len(frame).to_bytes(_HEADER_BYTES))
        self._writer.write(frame)

    def _replace_unsendable(self, message: _Message) -> _Message:
        """Turn a message that cannot be pickled into an error for its caller.

        Parameters
        ----------
        message : _Message
            Any message.

        Returns
        -------
        _Message
            The message itself if it can be sent. In place of a call, its
            cancellation, which the other end ignores.
        """
        kind, call_id, _ = message
        try:
            _ = _encode([message])
        except Exception as exc:
            if kind is not _Kind.CALL:
                return _Kind.FAILURE, call_id, Failure.of(exc, with_messages=self._with_messages)
            if (answer := self._waiting.get(call_id)) is not None and not answer.done():
                answer.set_exception(exc)
            return _Kind.CANCEL, call_id, None
        return message

    async def _read(self, reader: asyncio.StreamReader) -> None:
        """Handle messages until the connection ends.

        Parameters
        ----------
        reader : asyncio.StreamReader
            Incoming bytes.
        """
        try:
            while True:
                size = int.from_bytes(await reader.readexactly(_HEADER_BYTES))
                for kind, call_id, content in pickle.loads(await reader.readexactly(size)):
                    self._handle(_Kind(kind), call_id, content)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            self._disconnect()

    def _handle(self, kind: _Kind, call_id: int, content: object) -> None:
        """React to one message.

        Parameters
        ----------
        kind : _Kind
            Meaning of the message.
        call_id : int
            Call it belongs to.
        content : object
            Its content.
        """
        if kind is _Kind.CALL:
            method, arguments = cast(tuple[str, tuple[object, ...]], content)
            task = asyncio.create_task(self._answer(call_id, method, arguments))
            self._serving[call_id] = task
            task.add_done_callback(lambda _: self._serving.pop(call_id, None))
        elif kind is _Kind.CANCEL:
            if (served := self._serving.get(call_id)) is not None:
                _ = served.cancel()
        elif (answer := self._waiting.get(call_id)) is not None and not answer.done():
            # Without a waiting call, the caller was cancelled in the meantime.
            if kind is _Kind.FAILURE:
                answer.set_exception(cast(Failure, content).to_error())
            else:
                answer.set_result(content)

    async def _answer(self, call_id: int, method: str, arguments: tuple[object, ...]) -> None:
        """Run a handler and send its outcome.

        Parameters
        ----------
        call_id : int
            Call to answer.
        method : str
            Name of the handler.
        arguments : tuple[object, ...]
            Its arguments.
        """
        try:
            result = await self._handlers[method](*arguments)
        except Exception as exc:
            self._send(_Kind.FAILURE, call_id, Failure.of(exc, with_messages=self._with_messages))
        else:
            self._send(_Kind.RESULT, call_id, result)

    def _disconnect(self) -> None:
        """Fail the calls that wait and drop the ones being served."""
        self._closed.set()
        if self._writer is not None:
            self._writer.close()
        for answer in self._waiting.values():
            if not answer.done():
                answer.set_exception(ChannelClosedError("The engine stopped before the request finished."))
        for task in self._serving.values():
            _ = task.cancel()


def _encode(messages: Sequence[_Message]) -> bytes:
    """Pickle the messages of a frame.

    Parameters
    ----------
    messages : Sequence[_Message]
        The messages.

    Returns
    -------
    bytes
        The frame without its length.
    """
    # As plain numbers the kinds take a tenth of the space.
    return pickle.dumps([(int(kind), *rest) for kind, *rest in messages], pickle.HIGHEST_PROTOCOL)
