"""How batches are formed, run, split, and cancelled; on a virtual clock."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Hashable, Sequence
from contextlib import asynccontextmanager
from typing import cast

import pytest

from anybatch.batcher import BatchConfig, Batcher, BatchReport, ModelSlot, Outcome
from anybatch.context import RequestContext
from anybatch.errors import EngineStoppedError, InvalidInputError, StageError

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend(virtual_time: tuple[str, dict[str, object]]) -> tuple[str, dict[str, object]]:
    return virtual_time


class FakeStage:
    """Upper-cases items, taking `seconds` per batch, and records the batches."""

    def __init__(self, seconds: float = 0.0, poison: str | None = None) -> None:
        self.seconds: float = seconds
        self.poison: str | None = poison
        self.batches: list[list[str]] = []
        self.started_at: list[float] = []

    async def __call__(self, batch: list[str]) -> Sequence[str]:
        self.batches.append(batch)
        self.started_at.append(asyncio.get_running_loop().time())
        await asyncio.sleep(self.seconds)
        if self.poison in batch:
            raise ValueError("secret content of the input")
        return [item.upper() for item in batch]


@asynccontextmanager
async def running(
    stage: Callable[[list[str]], Awaitable[Outcome[str]]],
    *,
    size: int = 4,
    wait_ms: float = 10,
    key: Callable[[str], Hashable] | None = None,
    slot: ModelSlot | None = None,
    name: str = "stage",
    max_tokens: int | None = None,
    on_batch: Callable[[BatchReport], None] | None = None,
) -> AsyncGenerator[Batcher[str, str], None]:
    batcher = Batcher(
        name,
        stage,
        config=BatchConfig(size, wait_ms),
        key=key,
        slot=slot or ModelSlot(),
        max_tokens=max_tokens,
        on_batch=on_batch,
    )
    batcher.start()
    try:
        yield batcher
    finally:
        await batcher.close()


def request(name: str = "r") -> RequestContext:
    return RequestContext(name)


async def test_full_batch_starts_without_waiting() -> None:
    stage = FakeStage()
    async with running(stage, size=2, wait_ms=1000) as batcher:
        results = await asyncio.gather(batcher.map(["a"], request()), batcher.map(["b"], request()))
    assert results == [["A"], ["B"]]
    assert stage.batches == [["a", "b"]]
    assert stage.started_at == [0.0]


async def test_batch_is_limited_by_tokens() -> None:
    stage = FakeStage()
    async with running(stage, size=4, wait_ms=0, max_tokens=5) as batcher:
        # An item over the limit runs alone, and "e" does not pass the longer "dddd".
        items = ["aa", "bbb", "cccccccc", "f", "dddd", "gg", "e"]
        assert await batcher.map(items, request()) == [item.upper() for item in items]
    assert stage.batches == [["aa", "bbb"], ["cccccccc"], ["f", "dddd"], ["gg", "e"]]


async def test_batch_full_of_tokens_starts_without_waiting() -> None:
    stage = FakeStage()
    async with running(stage, size=4, wait_ms=10, max_tokens=5) as batcher:
        assert await batcher.map(["aa", "bbb", "c"], request()) == ["AA", "BBB", "C"]
    assert stage.batches == [["aa", "bbb"], ["c"]]
    assert stage.started_at == pytest.approx([0.0, 0.010])


async def test_cancelled_items_do_not_count_as_tokens() -> None:
    stage = FakeStage()
    async with running(stage, size=4, wait_ms=10, max_tokens=5) as batcher:
        cancelled = asyncio.create_task(batcher.map(["aaaa"], request("cancelled")))
        await asyncio.sleep(0.001)
        _ = cancelled.cancel()
        _ = await asyncio.gather(cancelled, return_exceptions=True)
        assert await batcher.map(["bbbb"], request()) == ["BBBB"]
    assert stage.started_at == pytest.approx([0.011])


async def test_partial_batch_starts_after_max_wait() -> None:
    stage = FakeStage()
    async with running(stage, size=4, wait_ms=10) as batcher:
        assert await batcher.map(["a"], request()) == ["A"]
    assert stage.started_at == pytest.approx([0.010])


async def test_wait_is_counted_from_the_oldest_item() -> None:
    stage = FakeStage()

    async def later(batcher: Batcher[str, str]) -> list[str]:
        await asyncio.sleep(0.006)
        return await batcher.map(["b"], request())

    async with running(stage, size=4, wait_ms=10) as batcher:
        _ = await asyncio.gather(batcher.map(["a"], request()), later(batcher))
    assert stage.batches == [["a", "b"]]
    assert stage.started_at == pytest.approx([0.010])


async def test_zero_wait_starts_at_once() -> None:
    stage = FakeStage()
    async with running(stage, wait_ms=0) as batcher:
        _ = await batcher.map(["a"], request())
    assert stage.started_at == [0.0]


async def test_batch_grows_while_the_model_is_busy() -> None:
    stage = FakeStage(seconds=1.0)

    async def later(batcher: Batcher[str, str], delay: float, item: str) -> list[str]:
        await asyncio.sleep(delay)
        return await batcher.map([item], request())

    async with running(stage, size=8, wait_ms=0) as batcher:
        _ = await asyncio.gather(*(later(batcher, 0.1 * index, item) for index, item in enumerate("abcd")))
    # b, c, and d were overdue long before the slot was free, yet share a batch.
    assert stage.batches == [["a"], ["b", "c", "d"]]


async def test_outputs_keep_the_input_order_over_several_batches() -> None:
    stage = FakeStage()
    items = [f"item{index}" for index in range(11)]
    async with running(stage, size=4) as batcher:
        assert await batcher.map(items, request()) == [item.upper() for item in items]
    assert [len(batch) for batch in stage.batches] == [4, 4, 3]


async def test_empty_input_does_not_reach_the_model() -> None:
    stage = FakeStage()
    async with running(stage) as batcher:
        assert await batcher.map([], request()) == []
    assert stage.batches == []


async def test_only_equal_keys_share_a_batch() -> None:
    stage = FakeStage()
    async with running(stage, size=4, key=len) as batcher:
        assert await batcher.map(["a", "bb", "c", "dd"], request()) == ["A", "BB", "C", "DD"]
    assert sorted(stage.batches) == [["a", "c"], ["bb", "dd"]]


async def test_rare_key_is_not_starved_by_a_popular_one() -> None:
    stage = FakeStage(seconds=1.0)
    async with running(stage, size=2, wait_ms=10, key=len) as batcher:
        popular = asyncio.create_task(batcher.map(["a", "b"] * 5, request("popular")))
        await asyncio.sleep(0.5)
        _ = await batcher.map(["rare"], request("rare"))
        # Queued behind four batches, but only those submitted before it.
        assert stage.batches[-1] == ["rare"]
        flood = asyncio.create_task(batcher.map(["c", "d"] * 5, request("flood")))
        await asyncio.sleep(0)
        assert await batcher.map(["last"], request("last")) == ["LAST"]
        _ = await asyncio.gather(popular, flood)


async def test_large_request_does_not_hold_back_a_small_one() -> None:
    stage = FakeStage(seconds=1.0)
    async with running(stage, size=4, wait_ms=0) as batcher:
        document = asyncio.create_task(batcher.map([f"d{index}" for index in range(100)], request("document")))
        await asyncio.sleep(0.5)
        assert await batcher.map(["r1", "r2"], request("receipt")) == ["R1", "R2"]
        # Both lines went into the very next batch, ahead of 94 older ones.
        assert {"r1", "r2"} < set(stage.batches[1])
        _ = document.cancel()


async def test_stages_share_the_model_and_alternate() -> None:
    order: list[str] = []
    running_now = 0

    def stage(name: str) -> Callable[[list[str]], "asyncio.Future[Sequence[str]]"]:
        async def run(batch: list[str]) -> Sequence[str]:
            nonlocal running_now
            running_now += 1
            assert running_now == 1
            order.append(name)
            await asyncio.sleep(1)
            running_now -= 1
            return batch

        return lambda batch: asyncio.ensure_future(run(batch))

    slot = ModelSlot()
    async with (
        running(stage("detect"), size=1, wait_ms=0, slot=slot) as detect,
        running(stage("recognize"), size=1, wait_ms=0, slot=slot) as recognize,
    ):
        _ = await asyncio.gather(detect.map(["a"] * 3, request()), recognize.map(["b"] * 3, request()))
    assert order == ["detect", "recognize"] * 3


async def test_bad_item_fails_only_its_own_request() -> None:
    stage = FakeStage(poison="bad")
    async with running(stage, size=8) as batcher:
        results = await asyncio.gather(
            *(batcher.map([item], request(item)) for item in ["a", "b", "bad", "c", "d"]),
            return_exceptions=True,
        )
    failure = results.pop(2)
    assert results == [["A"], ["B"], ["C"], ["D"]]
    assert isinstance(failure, StageError)
    assert isinstance(failure.__cause__, ValueError)
    assert "secret" not in str(failure)


async def test_invalid_input_error_reaches_the_caller_unchanged() -> None:
    async def reject(batch: list[str]) -> Sequence[str]:
        raise InvalidInputError("The image is empty.")

    async with running(lambda batch: asyncio.ensure_future(reject(batch))) as batcher:
        with pytest.raises(InvalidInputError, match="The image is empty"):
            _ = await batcher.map(["a"], request())


async def test_wrong_number_of_outputs_is_reported_without_retries() -> None:
    calls = 0

    async def broken(batch: list[str]) -> Sequence[str]:
        nonlocal calls
        calls += 1
        return batch[:1]

    async with running(lambda batch: asyncio.ensure_future(broken(batch))) as batcher:
        with pytest.raises(StageError, match="returned 1 outputs for 3 items"):
            _ = await batcher.map(["a", "b", "c"], request())
    assert calls == 1


async def test_cancelled_items_never_reach_the_model() -> None:
    stage = FakeStage(seconds=1.0)
    async with running(stage, size=8, wait_ms=0) as batcher:
        first = asyncio.create_task(batcher.map(["first"], request()))
        await asyncio.sleep(0.1)
        cancelled = asyncio.create_task(batcher.map(["x", "y"], request()))
        kept = asyncio.create_task(batcher.map(["kept"], request()))
        await asyncio.sleep(0.1)
        _ = cancelled.cancel()
        assert await asyncio.gather(first, kept) == [["FIRST"], ["KEPT"]]
    assert cancelled.cancelled()
    assert stage.batches == [["first"], ["kept"]]


async def test_cancelling_one_call_keeps_the_other_calls_of_the_request() -> None:
    stage = FakeStage(seconds=1.0)
    owner = request()
    async with running(stage, size=8, wait_ms=0) as batcher:
        first = asyncio.create_task(batcher.map(["first"], owner))
        await asyncio.sleep(0.1)
        cancelled = asyncio.create_task(batcher.map(["x"], owner))
        kept = asyncio.create_task(batcher.map(["kept"], owner))
        await asyncio.sleep(0.1)
        _ = cancelled.cancel()
        assert await asyncio.gather(first, kept) == [["FIRST"], ["KEPT"]]
    assert stage.batches == [["first"], ["kept"]]


async def test_failed_item_cancels_its_queued_siblings() -> None:
    stage = FakeStage(seconds=1.0, poison="bad")
    async with running(stage, size=1, wait_ms=0) as batcher:
        with pytest.raises(StageError):
            _ = await batcher.map(["bad", "b", "c", "d"], request())
        assert await batcher.map(["next"], request()) == ["NEXT"]
    # b was already taken when the failure arrived; c and d never ran.
    assert stage.batches in ([["bad"], ["next"]], [["bad"], ["b"], ["next"]])


async def test_close_fails_running_and_waiting_requests() -> None:
    stage = FakeStage(seconds=100.0)
    async with running(stage, size=1, wait_ms=0) as batcher:
        calls = [asyncio.create_task(batcher.map([item], request())) for item in "ab"]
        await asyncio.sleep(1)
        await batcher.close()
        results = await asyncio.gather(*calls, return_exceptions=True)
        assert [type(result) for result in results] == [EngineStoppedError, EngineStoppedError]
        with pytest.raises(EngineStoppedError):
            _ = await batcher.map(["c"], request())


async def test_timings_describe_the_request() -> None:
    stage = FakeStage(seconds=2.0)
    big, small = request("big"), request("small")
    async with running(stage, size=4, wait_ms=10) as batcher:
        _ = await asyncio.gather(batcher.map(list("abcde"), big), batcher.map(["z"], small))
    timing = small.stages["stage"]
    assert (timing.items, timing.batches, timing.largest_batch) == (1, 1, 4)
    assert timing.infer_seconds == pytest.approx(2.0)
    timing = big.stages["stage"]
    assert (timing.items, timing.batches, timing.largest_batch) == (5, 2, 4)
    assert timing.infer_seconds == pytest.approx(4.0)
    assert timing.queue_seconds == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("size", "wait_ms"),
    [(0, 5), (1, -1), (1, float("inf")), (1, float("nan"))],
    ids=["no items", "negative wait", "endless wait", "nan wait"],
)
def test_config_rejects_limits_that_would_hang(size: int, wait_ms: float) -> None:
    with pytest.raises(ValueError, match="must be"):
        _ = BatchConfig(max_batch_size=size, max_wait_ms=wait_ms)


def background(name: str = "b") -> RequestContext:
    return RequestContext(name, is_background=True)


async def test_background_items_get_only_the_free_places() -> None:
    stage = FakeStage(seconds=1.0)
    async with running(stage, size=2, wait_ms=0) as batcher:
        job = asyncio.create_task(batcher.map([f"job{index}" for index in range(6)], background()))
        await asyncio.sleep(0.5)
        _ = await asyncio.gather(*(batcher.map([item], request(item)) for item in "abc"), job)
    assert stage.batches == [["job0", "job1"], ["a", "b"], ["c", "job2"], ["job3", "job4"], ["job5"]]


async def test_background_batch_does_not_start_while_a_request_waits_for_others() -> None:
    stage = FakeStage(seconds=1.0)
    async with running(stage, size=2, wait_ms=10, key=len) as batcher:
        waiting = asyncio.create_task(batcher.map(["a"], request()))
        await asyncio.sleep(0)
        _ = await asyncio.gather(batcher.map(["job1", "job2"], background()), waiting)
    assert stage.batches == [["a"], ["job1", "job2"]]
    assert stage.started_at == pytest.approx([0.010, 1.010])


async def test_cancelled_background_items_leave_the_queue() -> None:
    stage = FakeStage(seconds=1.0)
    async with running(stage, size=1, wait_ms=0) as batcher:
        first = asyncio.create_task(batcher.map(["a"], request()))
        await asyncio.sleep(0.5)
        job = asyncio.create_task(batcher.map(["job"], background()))
        await asyncio.sleep(0)
        _ = job.cancel()
        _ = await first
        assert await batcher.map(["b"], request()) == ["B"]
    assert stage.batches == [["a"], ["b"]]


async def test_key_that_cannot_be_hashed_leaves_nothing_in_the_queue() -> None:
    def key(item: str) -> Hashable:
        return cast(Hashable, [item]) if item == "bad" else item

    stage = FakeStage()
    async with running(stage, key=key) as batcher:
        with pytest.raises(TypeError, match="unhashable"):
            _ = await batcher.map(["good", "bad"], request())
        assert await batcher.map(["next"], request()) == ["NEXT"]
        await asyncio.sleep(1)
    assert stage.batches == [["next"]]


class FakeDevice:
    """Upper-cases items like a GPU: starting takes 0.1 s, and results come `seconds` after the previous ones."""

    def __init__(self, seconds: float = 1.0, poison: str | None = None) -> None:
        self.seconds: float = seconds
        self.poison: str | None = poison
        self.batches: list[list[str]] = []
        self.started_at: list[float] = []
        self._free_at: float = 0.0

    async def __call__(self, batch: list[str]) -> Outcome[str]:
        loop = asyncio.get_running_loop()
        self.batches.append(batch)
        self.started_at.append(loop.time())
        await asyncio.sleep(0.1)
        self._free_at = ready_at = max(loop.time(), self._free_at) + self.seconds

        async def wait() -> Sequence[str]:
            await asyncio.sleep(ready_at - loop.time())
            if self.poison in batch:
                raise ValueError("found out late")
            return [item.upper() for item in batch]

        return wait


async def test_next_batch_starts_while_results_are_computed() -> None:
    device = FakeDevice()
    reports: list[BatchReport] = []
    async with running(device, size=2, wait_ms=0, on_batch=reports.append) as batcher:
        assert await batcher.map(list("abcdef"), request()) == list("ABCDEF")
        ended_at = asyncio.get_running_loop().time()
    assert device.batches == [["a", "b"], ["c", "d"], ["e", "f"]]
    # The third waits for the first: never more than two at once.
    assert device.started_at == pytest.approx([0.0, 0.1, 1.1])
    assert ended_at == pytest.approx(3.1)
    # Batches overlap, yet the model was not busy for longer than it ran.
    assert sum(report.infer_seconds for report in reports) == pytest.approx(3.1)


async def test_smaller_batch_waits_for_company_until_the_results_are_there() -> None:
    device = FakeDevice()

    async def later(batcher: Batcher[str, str], delay: float, item: str) -> list[str]:
        await asyncio.sleep(delay)
        return await batcher.map([item], request())

    async with running(device, size=8, wait_ms=0) as batcher:
        _ = await asyncio.gather(
            batcher.map(["a", "b", "c"], request()), later(batcher, 0.2, "d"), later(batcher, 0.9, "e")
        )
    assert device.batches == [["a", "b", "c"], ["d", "e"]]
    assert device.started_at == pytest.approx([0.0, 1.1])


async def test_waiting_batch_starts_early_once_it_is_large_enough() -> None:
    device = FakeDevice()
    async with running(device, size=8, wait_ms=0) as batcher:
        first = asyncio.create_task(batcher.map(["a", "b"], request()))
        await asyncio.sleep(0.2)
        second = asyncio.create_task(batcher.map(["c"], request()))
        await asyncio.sleep(0.2)
        _ = await asyncio.gather(first, second, batcher.map(["d"], request()))
    assert device.batches == [["a", "b"], ["c", "d"]]
    assert device.started_at == pytest.approx([0.0, 0.4])


async def test_small_stage_is_not_starved_by_a_busy_one() -> None:
    device, slot = FakeDevice(), ModelSlot()
    async with (
        running(device, size=4, wait_ms=0, slot=slot, name="detect") as detect,
        running(device, size=4, wait_ms=0, slot=slot, name="recognize") as recognize,
    ):
        flood = asyncio.create_task(detect.map(["d"] * 40, request()))
        await asyncio.sleep(0.5)
        assert await recognize.map(["r"], request()) == ["R"]
        assert device.batches.index(["r"]) == 3
        _ = await flood


async def test_failure_of_late_results_is_split_and_spares_the_next_batch() -> None:
    device = FakeDevice(poison="bad")
    async with running(device, size=2, wait_ms=0) as batcher:
        results = await asyncio.gather(
            *(batcher.map([item], request(item)) for item in ["a", "bad", "c", "d"]), return_exceptions=True
        )
    failure = results.pop(1)
    assert results == [["A"], ["C"], ["D"]]
    assert isinstance(failure, StageError)
    assert device.batches == [["a", "bad"], ["c", "d"], ["a"], ["bad"]]


async def test_close_fails_batches_whose_results_are_not_there() -> None:
    device = FakeDevice(seconds=100.0)
    async with running(device, size=1, wait_ms=0) as batcher:
        calls = [asyncio.create_task(batcher.map([item], request())) for item in "abc"]
        await asyncio.sleep(1)
        assert len(device.batches) == 2
        await batcher.close()
        results = await asyncio.gather(*calls, return_exceptions=True)
    assert [type(result) for result in results] == [EngineStoppedError] * 3
