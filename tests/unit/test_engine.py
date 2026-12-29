"""The engine with real threads; events, not sleeps, control the order."""

import asyncio
import io
import threading
from collections.abc import Iterable
from typing import override

import numpy as np
import pytest
from PIL import Image as PilImage
from structlog.testing import capture_logs

from anybatch import (
    BatchConfig,
    Engine,
    EngineStoppedError,
    Image,
    InferenceResult,
    InvalidInputError,
    Model,
    OverloadedError,
    Params,
    RequestTimeoutError,
    StageError,
    batched,
)
from anybatch.inputs import Regions
from anybatch.model import Deferred

pytestmark = pytest.mark.anyio


class Scale(Params):
    factor: int = 2


class Multiplier(Model[int, Scale]):
    """Does not call super().__init__(), as the API allows."""

    task = "predict"

    def __init__(self) -> None:
        self.threads: set[str] = set()
        self.batches: list[int] = []

    @override
    def load(self) -> None:
        self.threads.add(threading.current_thread().name)

    @batched(max_batch_size=4, max_wait_ms=1000)
    def forward(self, batch: list[tuple[int, int]]) -> list[int]:
        self.threads.add(threading.current_thread().name)
        self.batches.append(len(batch))
        return [number * factor for number, factor in batch]

    @override
    async def run(self, item: int, params: Scale) -> int:
        return await self.forward((item, params.factor))


class Gated(Model[str, Params]):
    """Blocks the model thread until the test opens the gate."""

    task = "predict"

    def __init__(self) -> None:
        self.entered: threading.Event = threading.Event()
        self.gate: threading.Event = threading.Event()

    @batched(max_batch_size=1, max_wait_ms=0)
    def forward(self, batch: list[str]) -> list[str]:
        self.entered.set()
        assert self.gate.wait(timeout=10)
        return batch

    async def wait_entered(self) -> None:
        assert await asyncio.to_thread(self.entered.wait, 10)


async def test_concurrent_requests_share_a_batch_and_keep_their_params() -> None:
    model = Multiplier()
    async with Engine(model) as engine:
        results = await asyncio.gather(*(engine.infer(number, {"factor": number}) for number in range(1, 5)))
    assert [result.output for result in results] == [1, 4, 9, 16]
    assert model.batches == [4]
    assert results[0].stages["forward"].largest_batch == 4


async def test_load_and_stages_run_in_one_thread() -> None:
    model = Multiplier()
    async with Engine(model, batch_configs={"forward": BatchConfig(1, 0)}) as engine:
        _ = await asyncio.gather(*(engine.infer(number) for number in range(5)))
    assert len(model.threads) == 1
    assert threading.current_thread().name not in model.threads
    assert model.batches == [1] * 5


class Device(Model[str, Params]):
    """Leaves the results of the first batch for later, and gives them only when the second has started."""

    task = "predict"

    def __init__(self) -> None:
        self.second_started: threading.Event = threading.Event()
        self.threads: dict[str, set[str]] = {"start": set(), "finish": set()}

    @batched(max_batch_size=1, max_wait_ms=0)
    def forward(self, batch: list[str]) -> Deferred[str]:
        self.threads["start"].add(threading.current_thread().name)
        if batch == ["b"]:
            self.second_started.set()

        def finish() -> Iterable[str]:
            self.threads["finish"].add(threading.current_thread().name)
            assert self.second_started.wait(timeout=10)
            return (item.upper() for item in batch)

        return Deferred(finish)


async def test_model_thread_starts_the_next_batch_before_the_results_are_there() -> None:
    model = Device()
    async with Engine(model) as engine:
        results = await asyncio.gather(engine.infer("a"), engine.infer("b"))
    assert [result.output for result in results] == ["A", "B"]
    assert len(model.threads["start"]) == len(model.threads["finish"]) == 1
    assert model.threads["start"].isdisjoint(model.threads["finish"])


class Choosy(Multiplier):
    """Can prepare ahead, and does not unless asked."""

    def set_prepare_ahead(self, wanted: bool | None) -> bool:
        return bool(wanted)


@pytest.mark.parametrize(
    ("model", "wanted", "is_on"),
    [(Choosy, None, False), (Choosy, True, True), (Choosy, False, False), (Multiplier, True, False)],
    ids=["left to the model", "on", "off", "impossible"],
)
def test_preparing_ahead_is_chosen_by_the_operator_or_the_model(
    model: type[Multiplier], wanted: bool | None, is_on: bool
) -> None:
    with capture_logs() as logs:
        engine = Engine(model(), prepare_ahead=wanted)
    assert engine.prepares_ahead is is_on
    assert [log["event"] for log in logs] == (["prepare_ahead_ignored"] if wanted and not is_on else [])


def test_direct_call_waits_for_the_results() -> None:
    assert Device().forward.direct(["b"]) == ["B"]


async def test_two_stage_model_mixes_lines_of_different_requests() -> None:
    class Ocr(Model[str, Params]):
        task = "ocr"
        batches: list[list[str]] = []

        @batched(max_batch_size=2, max_wait_ms=1000)
        def detect(self, pages: list[str]) -> list[list[str]]:
            return [page.split("|") for page in pages]

        @batched(max_batch_size=4, max_wait_ms=1000)
        def recognize(self, lines: list[str]) -> list[str]:
            self.batches.append(lines)
            return [line.upper() for line in lines]

        @override
        async def run(self, item: str, params: Params) -> str:
            lines = await self.offload(sorted, await self.detect(item))
            return " ".join(await self.recognize.map(lines))

    async with Engine(Ocr()) as engine:
        receipt, page = await asyncio.gather(engine.infer("total"), engine.infer("a|b|c"))
    assert (receipt.output, page.output) == ("TOTAL", "A B C")
    assert len(Ocr.batches) == 1
    assert set(page.stages) == {"detect", "recognize"}


@pytest.mark.parametrize(
    ("params", "field"),
    [({"facter": 3}, "facter"), ({"factor": "many"}, "factor")],
    ids=["unknown name", "wrong type"],
)
async def test_invalid_params_name_the_field_but_not_the_value(params: dict[str, object], field: str) -> None:
    async with Engine(Multiplier()) as engine:
        with pytest.raises(InvalidInputError, match=field) as caught:
            _ = await engine.infer(1, params)
        assert engine.pending == 0
    assert "many" not in str(caught.value)


async def test_overload_is_rejected_at_once_and_clears_later() -> None:
    model = Gated()
    async with Engine(model, max_pending=1) as engine:
        first = asyncio.create_task(engine.infer("a"))
        await model.wait_entered()
        with pytest.raises(OverloadedError):
            _ = await engine.infer("b")
        model.gate.set()
        assert (await first).output == "a"
        assert (await engine.infer("c")).output == "c"


async def test_timeout_frees_the_place_in_the_queue() -> None:
    model = Gated()
    async with Engine(model, timeout_seconds=0.05) as engine:
        with pytest.raises(RequestTimeoutError, match="0.05 s"):
            _ = await engine.infer("a")
        assert engine.pending == 0
        model.gate.set()


async def test_timeout_error_of_the_model_is_not_mistaken_for_ours() -> None:
    class Slow(Model):
        task = "predict"

        @override
        async def run(self, item: object, params: Params) -> object:
            raise TimeoutError("upstream")

    async with Engine(Slow()) as engine:
        with pytest.raises(TimeoutError, match="upstream"):
            _ = await engine.infer(1)


async def test_stop_lets_running_requests_finish_and_refuses_new_ones() -> None:
    model = Gated()
    engine = Engine(model)
    await engine.start()
    running = asyncio.create_task(engine.infer("a"))
    await model.wait_entered()
    stopping = asyncio.create_task(engine.stop())
    await asyncio.sleep(0)
    with pytest.raises(EngineStoppedError, match="stopping"):
        _ = await engine.infer("b")
    model.gate.set()
    assert (await running).output == "a"
    await stopping
    await engine.stop()


async def test_stop_gives_up_on_a_stuck_batch() -> None:
    model = Gated()
    engine = Engine(model, drain_seconds=0.05)
    await engine.start()
    stuck = asyncio.create_task(engine.infer("a"))
    await model.wait_entered()
    await engine.stop()
    with pytest.raises(EngineStoppedError):
        _ = await stuck
    model.gate.set()


async def test_failed_load_is_raised_and_leaves_the_engine_stopped() -> None:
    class Broken(Multiplier):
        @override
        def load(self) -> None:
            raise FileNotFoundError("weights.pt")

    engine = Engine(Broken())
    with pytest.raises(FileNotFoundError, match=r"weights\.pt"):
        await engine.start()
    with pytest.raises(EngineStoppedError):
        _ = await engine.infer(1)


async def test_model_cannot_be_shared_by_two_engines() -> None:
    model = Multiplier()
    async with Engine(model):
        with pytest.raises(RuntimeError, match="already run by another engine"):
            await Engine(model).start()


async def test_unknown_stage_in_batch_configs_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"Unknown stages \['detect'\]"):
        _ = Engine(Multiplier(), batch_configs={"detect": BatchConfig()})


class Panic(BaseException):
    """Like the panic of a library written in Rust: not an ``Exception``."""


@pytest.mark.parametrize("place", ["forward", "offload", "run"])
async def test_crash_that_is_not_an_exception_fails_only_its_request(place: str) -> None:
    class Fragile(Model[str, Params]):
        task = "predict"

        def crash(self, item: str, here: str) -> None:
            if item == "bad" and here == place:
                raise Panic

        @batched(max_batch_size=4, max_wait_ms=1000)
        def forward(self, batch: list[str]) -> list[str]:
            for item in batch:
                self.crash(item, "forward")
            return batch

        @override
        async def run(self, item: str, params: Params) -> str:
            self.crash(item, "run")
            await self.offload(self.crash, item, "offload")
            return await self.forward(item)

    async with Engine(Fragile(), batch_configs={"forward": BatchConfig(4, 5)}, timeout_seconds=5) as engine:
        first = await asyncio.gather(*(engine.infer(item) for item in ("a", "bad", "b")), return_exceptions=True)
        assert isinstance(first[1], StageError if place == "forward" else RuntimeError)
        assert [result.output for result in first if isinstance(result, InferenceResult)] == ["a", "b"]
        assert (await engine.infer("c")).output == "c"


async def test_large_overlapping_regions_take_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("anybatch.engine._REGION_PIXELS", 1)
    sizes: list[int] = []

    class Count(Model):
        task = "count"

        @batched(max_batch_size=8, max_wait_ms=20)
        def forward(self, images: list[Image]) -> list[int]:
            sizes.append(len(images))
            return [image.shape[1] for image in images]

    photo = np.zeros((10, 10, 3), np.uint8)
    boxes = [(0, 0, 4, 10), (4, 0, 10, 10), (0, 0, 9, 10), (0, 0, 10, 10)]
    async with Engine(Count()) as engine:
        assert await engine.infer_many([Regions(photo, boxes)]) == [4, 6, 9, 10]
        assert engine.pending == 0
    assert sizes == [2, 1, 1]


async def test_regions_come_from_the_full_size() -> None:
    """A model that takes photos decoded smaller still gets every pixel of a part."""

    class Shrinks(Model):
        task = "count"

        def least_image_scale(self, height: int, width: int) -> float:
            return 0.1

        @batched()
        def forward(self, images: list[Image]) -> list[tuple[int, ...]]:
            return [image.shape for image in images]

    file = io.BytesIO()
    PilImage.new("RGB", (160, 80)).save(file, "JPEG")
    async with Engine(Shrinks()) as engine:
        assert await engine.infer_many([file.getvalue()]) == [(10, 20, 3)]
        assert await engine.infer_many([Regions(file.getvalue(), [(0, 0, 160, 80)])]) == [(80, 160, 3)]
