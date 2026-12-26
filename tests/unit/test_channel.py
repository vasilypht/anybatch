"""Calls between two processes, here both ends in one event loop."""

import asyncio
import socket
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager

import pytest

from anybatch import EngineStoppedError, OverloadedError
from anybatch.server.channel import Channel, Handler
from anybatch.server.logs import ReportedError
from anybatch.server.metrics import ServerMetrics, render_metrics

pytestmark = pytest.mark.anyio


@asynccontextmanager
async def connected(handlers: Mapping[str, Handler]) -> AsyncGenerator[tuple[Channel, Channel], None]:
    """A caller and the end that has the handlers."""
    ours, theirs = socket.socketpair()
    caller, server = Channel({}), Channel(handlers)
    await caller.open(ours)
    await server.open(theirs)
    try:
        yield caller, server
    finally:
        await caller.close()
        await server.close()


async def test_slow_call_does_not_hold_up_the_next() -> None:
    gate = asyncio.Event()

    async def slow() -> str:
        _ = await gate.wait()
        return "slow"

    async def fast(value: bytes) -> bytes:
        return value

    async with connected({"slow": slow, "fast": fast}) as (caller, _):
        waiting = asyncio.create_task(caller.call("slow"))
        large = bytes(9_000_000)
        assert await caller.call("fast", large) == large
        assert not waiting.done()
        gate.set()
        assert await waiting == "slow"


async def test_errors_that_callers_tell_apart_keep_their_class() -> None:
    async def overloaded() -> None:
        raise OverloadedError("retry later")

    async with connected({"overloaded": overloaded}) as (caller, _):
        with pytest.raises(OverloadedError, match="retry later"):
            _ = await caller.call("overloaded")


async def test_unexpected_error_arrives_as_a_stack_without_its_message() -> None:
    async def broken() -> None:
        raise ValueError(" ".join(["passport", "1234"]))

    async with connected({"broken": broken}) as (caller, _):
        with pytest.raises(ReportedError) as caught:
            _ = await caller.call("broken")
    assert "ValueError" in caught.value.report
    assert "test_channel.py" in caught.value.report
    assert "passport 1234" not in caught.value.report


async def test_cancelled_call_is_cancelled_at_the_other_end() -> None:
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def endless() -> None:
        started.set()
        try:
            _ = await asyncio.Event().wait()
        finally:
            cancelled.set()

    async with connected({"endless": endless}) as (caller, _):
        call = asyncio.create_task(caller.call("endless"))
        async with asyncio.timeout(10):
            _ = await started.wait()
            _ = call.cancel()
            _ = await cancelled.wait()


async def test_end_of_the_other_process_fails_the_calls_and_stops_their_work() -> None:
    started, cancelled = asyncio.Event(), asyncio.Event()

    async def endless() -> None:
        started.set()
        try:
            _ = await asyncio.Event().wait()
        finally:
            cancelled.set()

    async with connected({"endless": endless}) as (caller, server):
        call = asyncio.create_task(caller.call("endless"))
        async with asyncio.timeout(10):
            _ = await started.wait()
            await server.close()
            with pytest.raises(EngineStoppedError, match="before the request finished"):
                await call
            assert cancelled.is_set()
            await caller.wait_closed()
        with pytest.raises(EngineStoppedError):
            _ = await caller.call("endless")


def test_metrics_of_several_processes_are_added_up() -> None:
    first, second = ServerMetrics(), ServerMetrics()
    first.requests.labels("200").inc(2)
    second.requests.labels("200").inc(3)
    second.requests.labels("429").inc()
    first.duration.observe(0.02)
    second.duration.observe(4)
    text = render_metrics([first.collect(), second.collect()]).decode()
    assert 'anybatch:requests_total{status="200"} 5.0' in text
    assert 'anybatch:requests_total{status="429"} 1.0' in text
    assert 'anybatch:request_duration_seconds_bucket{le="0.025"} 1.0' in text
    assert 'anybatch:request_duration_seconds_bucket{le="+Inf"} 2.0' in text
    assert "anybatch:request_duration_seconds_sum 4.02" in text
    assert text.count("# TYPE anybatch:requests_total") == 1


async def test_message_that_cannot_be_sent_does_not_take_others_along() -> None:
    async def echo(value: object) -> object:
        return value

    async def unsendable() -> object:
        return lambda: None

    async with connected({"echo": echo, "unsendable": unsendable}) as (caller, _), asyncio.timeout(5):
        # Sent within one step of the loop, so they share a frame.
        calls = [caller.call("echo", 1), caller.call("echo", lambda: None), caller.call("unsendable")]
        first, second, third = await asyncio.gather(*calls, return_exceptions=True)
        assert first == 1
        assert isinstance(second, Exception)
        assert isinstance(third, ReportedError)
        assert await caller.call("echo", 2) == 2
