"""Logging of the server to stdout: readable lines, or one JSON object per line.

Lines of anybatch (structlog) and of libraries (standard logging: uvicorn,
ultralytics) take the same path, so all of them look the same and JSON stays parseable::

    structlog.get_logger().info(...) ──┐
                                       ├─> shared processors ──> renderer ──> stdout
    logging.getLogger("uvicorn") ──────┘

Exception messages may quote a client's input, so they appear only at debug
level. The types and the stack are always there.
"""

import logging
import os
import sys
import traceback
from collections.abc import MutableMapping
from enum import StrEnum
from io import TextIOBase
from typing import TextIO, cast

import structlog
from structlog.typing import ExcInfo, Processor


class LogLevel(StrEnum):
    """Least severe level that is written."""

    DEBUG = "debug"
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


class LogFormat(StrEnum):
    """How a line looks: console for people, JSON for machines."""

    JSON = "json"
    CONSOLE = "console"


class ReportedError(Exception):
    """An error of another process, which sent its stack as text.

    Parameters
    ----------
    kind : str
        Name of the original class.
    report : str
        Rendered stack of the original, already without the messages unless
        the log may show them.

    Attributes
    ----------
    kind : str
        Name of the original class.
    report : str
        The same text, for the log.
    """

    def __init__(self, kind: str, report: str) -> None:
        super().__init__(kind)
        self.kind: str = kind
        self.report: str = report


def configure_logging(level: LogLevel, log_format: LogFormat, stream: TextIO | TextIOBase | None = None) -> None:
    """Send all logs of the process to one stream in one format.

    Lines for people have the local time, and colors if the stream is a
    terminal and ``NO_COLOR`` is not set. JSON has the time in UTC.

    Parameters
    ----------
    level : LogLevel
        Least severe level to write.
    log_format : LogFormat
        Rendering of a line.
    stream : TextIO | TextIOBase | None
        Where to write; stdout if ``None``.
    """
    output = stream or sys.stdout
    is_json = log_format is LogFormat.JSON
    shows_messages = level is LogLevel.DEBUG
    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="ts")
        if is_json
        else structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S", utc=False),
    ]

    def add_exception(logger: object, method: str, event: MutableMapping[str, object]) -> MutableMapping[str, object]:
        """Replace ``exc_info`` with a text field.

        Parameters
        ----------
        logger : object
            Unused; part of the processor interface.
        method : str
            Unused; part of the processor interface.
        event : MutableMapping[str, object]
            Fields of the line.

        Returns
        -------
        MutableMapping[str, object]
            The same fields with ``exception`` instead of ``exc_info``.
        """
        exc_info = event.pop("exc_info", None)
        error = exc_info if isinstance(exc_info, BaseException) else None
        if error is None and exc_info:
            error = cast(ExcInfo, exc_info if isinstance(exc_info, tuple) else sys.exc_info())[1]
        if error is not None:
            event["exception"] = format_exception(error, with_messages=shows_messages)
        return event

    renderer: Processor = (
        structlog.processors.JSONRenderer(ensure_ascii=False, default=str)
        if is_json
        else structlog.dev.ConsoleRenderer(
            colors=output.isatty() and not os.environ.get("NO_COLOR"),
            # The stack is text by now; the default formatter would warn about it.
            exception_formatter=structlog.dev.plain_traceback,
            sort_keys=False,
        )
    )

    structlog.configure(
        processors=[*shared, structlog.stdlib.ProcessorFormatter.wrap_for_formatter],
        wrapper_class=structlog.make_filtering_bound_logger(level.value),
        logger_factory=structlog.stdlib.LoggerFactory(),
    )
    handler = logging.StreamHandler(output)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared,
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, add_exception, renderer],
        )
    )
    root = logging.getLogger()
    root.handlers = [handler]
    # Libraries are noisy at debug level, and Pillow logs image metadata.
    root.setLevel(max(logging.INFO, logging.getLevelNamesMapping()[level.name]))
    logging.getLogger("anybatch").setLevel(level.name)
    logging.captureWarnings(True)


def exception_field(error: BaseException | None) -> dict[str, object]:
    """Choose how to attach an exception to a log line.

    An application run by another server may not have configured structlog. Its
    default output prints messages and local variables: the inputs of clients.

    Parameters
    ----------
    error : BaseException | None
        Exception to log.

    Returns
    -------
    dict[str, object]
        ``exc_info`` for the configured output to render, otherwise
        ``exception`` with the types and the stack as text.
    """
    if isinstance(error, ReportedError):
        return {"exception": error.report}
    if error is None or structlog.is_configured():
        return {"exc_info": error}
    return {"exception": format_exception(error, with_messages=False)}


def format_exception(error: BaseException, *, with_messages: bool) -> str:
    """Render an exception and its causes.

    Parameters
    ----------
    error : BaseException
        Exception to render.
    with_messages : bool
        Whether to include messages, which may quote a client's input.

    Returns
    -------
    str
        Python's own format; without messages, a type name takes their place.
    """
    if with_messages:
        return "".join(traceback.format_exception(error))
    parts: list[str] = []
    current: BaseException | None = error
    while current is not None:
        frames = "".join(traceback.format_tb(current.__traceback__))
        parts.append(f"{frames}{type(current).__name__}")
        current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
    return "\n\nCaused by:\n\n".join(parts)
