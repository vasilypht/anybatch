"""Shared fixtures: an event loop whose clock jumps instead of sleeping."""

import asyncio
import selectors
import shutil
import subprocess
import time
from collections.abc import Generator
from pathlib import Path
from typing import cast, override

import pytest
import redis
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


@pytest.fixture(scope="session")
def redis_url(tmp_path_factory: pytest.TempPathFactory) -> Generator[str, None, None]:
    """Run a real Redis that listens only on a socket file."""
    program = shutil.which("redis-server") or shutil.which("valkey-server")
    if program is None:
        pytest.skip("Needs redis-server, for example from: apt install redis-server")
    directory: Path = tmp_path_factory.mktemp("redis")
    path = directory / "redis.sock"
    options = ["--port", "0", "--unixsocket", str(path), "--dir", str(directory), "--save", ""]
    with subprocess.Popen([program, *options], stdout=subprocess.DEVNULL) as process:
        try:
            deadline = time.monotonic() + 10
            while not path.exists():
                assert process.poll() is None and time.monotonic() < deadline, "Redis did not start."
                time.sleep(0.01)
            with redis.Redis.from_url(f"unix://{path}") as client:
                assert client.ping()
            yield f"unix://{path}"
        finally:
            process.terminate()
