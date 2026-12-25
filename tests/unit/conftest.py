"""Shared fixtures: an event loop whose clock jumps instead of sleeping."""

import asyncio
import selectors
from typing import cast, override

import pytest
from server_modes import ServeHttp, api_servers, one_process


class _JumpingSelector(selectors.DefaultSelector):
    """Skips the time the loop would sleep and moves the clock forward by it."""

    def __init__(self) -> None:
        super().__init__()
        self.now: float = 0.0

    @override
    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        # None means that no timer is set, so only real I/O could wake the
        # loop. These tests have none: waiting would hang instead of failing.
        if timeout is None:
            raise RuntimeError("Deadlock: every task waits and no timer is set.")
        self.now += timeout
        return super().select(0)


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    """Runs timeouts of any length instantly and in a deterministic order.

    Not for code that uses threads: the clock would jump while they work.
    """

    def __init__(self) -> None:
        self._jumping: _JumpingSelector = _JumpingSelector()
        super().__init__(self._jumping)

    @override
    def time(self) -> float:
        return self._jumping.now


@pytest.fixture
def anyio_backend() -> tuple[str, dict[str, object]]:
    return "asyncio", {}


@pytest.fixture
def virtual_time() -> tuple[str, dict[str, object]]:
    return "asyncio", {"loop_factory": VirtualTimeLoop}


@pytest.fixture(params=[one_process, api_servers], ids=["one process", "api servers"])
def serve_http(request: pytest.FixtureRequest) -> ServeHttp:
    """Serve a backend in process, in each of the ways the server can run."""
    return cast(ServeHttp, request.param)
