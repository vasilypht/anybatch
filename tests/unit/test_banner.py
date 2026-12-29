"""The banner: what a person sees, and that programs do not."""

import io
import re
import sys
from typing import override

import pytest
from rich.console import Console

from anybatch.banner import print_banner, print_server_banner
from anybatch.config import EngineMode, ServerConfig


class _Stream(io.StringIO):
    """Text stream that may claim to be a terminal."""

    def __init__(self, *, is_terminal: bool, encoding: str = "utf-8") -> None:
        super().__init__()
        self._is_terminal: bool = is_terminal
        self._encoding: str = encoding

    @property
    @override
    def encoding(self) -> str:  # pyright: ignore[reportIncompatibleVariableOverride] - StringIO has no setter either
        return self._encoding

    @override
    def isatty(self) -> bool:
        return self._is_terminal


def printed(width: int, encoding: str = "utf-8") -> str:
    stream = _Stream(is_terminal=True, encoding=encoding)
    print_banner(Console(file=stream, width=width, color_system=None), {"model": "toy"})
    return stream.getvalue()


@pytest.mark.parametrize("width", [30, 76, 77, 120])
def test_banner_fits_the_terminal(width: int) -> None:
    text = printed(width)
    assert max(map(len, text.splitlines())) <= width
    assert "●━━" in text
    assert "toy" in text


def test_old_encoding_gets_no_drawing() -> None:
    assert printed(100, "cp1252").isascii()


def server_banner(
    monkeypatch: pytest.MonkeyPatch, config: ServerConfig, *, is_terminal: bool = True, ahead: bool = False
) -> str:
    stream = _Stream(is_terminal=is_terminal)
    monkeypatch.setattr(sys, "stderr", stream)
    print_server_banner(config, "toy", "ocr", prepares_ahead=ahead)
    return stream.getvalue()


def test_server_banner_names_addresses_that_open(monkeypatch: pytest.MonkeyPatch) -> None:
    text = server_banner(monkeypatch, ServerConfig(host="0.0.0.0", port=9000, engine=EngineMode.PROCESS))
    assert "http://localhost:9000/v1/ocr" in text
    assert "http://localhost:9000/playground" in text
    assert "own process" in text


def test_server_banner_leaves_out_what_is_off_or_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "/docs" not in server_banner(monkeypatch, ServerConfig(docs=False))
    assert "http" not in server_banner(monkeypatch, ServerConfig(port=0))


@pytest.mark.parametrize(("ahead", "word"), [(True, "on"), (False, "off")])
def test_server_banner_tells_whether_batches_are_prepared_ahead(
    monkeypatch: pytest.MonkeyPatch, ahead: bool, word: str
) -> None:
    text = re.sub(r"\x1b\[[\d;]*m", "", server_banner(monkeypatch, ServerConfig(), ahead=ahead))
    assert ["prepare", "ahead", word] in [line.split() for line in text.splitlines()]


def test_no_banner_without_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    assert server_banner(monkeypatch, ServerConfig(), is_terminal=False) == ""
