"""Formats of the log and privacy of exceptions in it."""

import io
import json
import logging
from collections.abc import Generator
from typing import override

import pytest
import structlog

from anybatch.config import ServerConfig
from anybatch.server.logs import LogFormat, LogLevel, configure_logging, format_exception


class Terminal(io.StringIO):
    """A stream that says it is a terminal."""

    @override
    def isatty(self) -> bool:
        return True


@pytest.fixture
def _own_logging() -> Generator[None, None, None]:
    """Put back the logging that the tests change for the whole process."""
    root, package = logging.getLogger(), logging.getLogger("anybatch")
    handlers, levels = root.handlers, (root.level, package.level)
    yield
    root.handlers = handlers
    root.setLevel(levels[0])
    package.setLevel(levels[1])
    logging.captureWarnings(False)
    structlog.reset_defaults()


def write_failure(stream: io.StringIO, log_format: LogFormat, level: LogLevel = LogLevel.INFO) -> str:
    configure_logging(level, log_format, stream)
    try:
        raise ValueError(" ".join(["passport", "1234"]))
    except ValueError as exc:
        structlog.get_logger("anybatch.test").error("request_failed", exc_info=exc, status=500, inputs=1)
    return stream.getvalue()


def test_logs_are_for_people_by_default() -> None:
    assert ServerConfig().log_format is LogFormat.CONSOLE


@pytest.mark.usefixtures("_own_logging")
def test_console_has_colors_only_in_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    plain = write_failure(io.StringIO(), LogFormat.CONSOLE)
    assert "\x1b[" not in plain
    assert "request_failed" in plain
    assert "status=500 inputs=1" in plain
    assert "\x1b[" in write_failure(Terminal(), LogFormat.CONSOLE)
    monkeypatch.setenv("NO_COLOR", "1")
    assert "\x1b[" not in write_failure(Terminal(), LogFormat.CONSOLE)


@pytest.mark.usefixtures("_own_logging")
@pytest.mark.parametrize("log_format", LogFormat)
def test_both_formats_hide_messages_of_exceptions_above_debug(log_format: LogFormat) -> None:
    hidden = write_failure(io.StringIO(), log_format)
    assert "passport 1234" not in hidden
    assert "ValueError" in hidden
    assert "test_logs.py" in hidden
    assert "passport 1234" in write_failure(io.StringIO(), log_format, LogLevel.DEBUG)


@pytest.mark.usefixtures("_own_logging")
def test_json_is_one_object_per_line() -> None:
    line = write_failure(Terminal(), LogFormat.JSON)
    assert line.count("\n") == 1
    event = json.loads(line)
    assert event["event"] == "request_failed"
    assert event["status"] == 500
    assert event["ts"].endswith("Z")


def test_exception_messages_are_written_only_on_request() -> None:
    try:
        try:
            raise ValueError(" ".join(["passport", "1234"]))
        except ValueError as exc:
            raise RuntimeError(f"wrapper: {exc}") from exc
    except RuntimeError as exc:
        error = exc
    hidden = format_exception(error, with_messages=False)
    assert "passport 1234" not in hidden
    assert "RuntimeError" in hidden
    assert "ValueError" in hidden
    assert "test_logs.py" in hidden
    assert "passport 1234" in format_exception(error, with_messages=True)
