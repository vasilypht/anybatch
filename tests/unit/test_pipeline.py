"""Pipelines of the client: order, branches, retries, and mistakes found early."""

import ast
import asyncio
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Literal, override

import httpx2
import pytest
from anybatch_client import AsyncClient, OverloadedError, _pipeline_graph, _pipeline_run
from anybatch_client.pipeline import (
    Branch,
    Callback,
    Chain,
    Component,
    Event,
    Outcome,
    Pipeline,
    PipelineError,
    StepError,
)

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class QuickPipeline(Pipeline):
    """Records the waits before retries instead of sleeping."""

    waits: list[float]

    @override
    async def _sleep(self, seconds: float) -> None:
        self.waits = [*getattr(self, "waits", []), seconds]


class Split(Component):
    async def run(self, line: str) -> list[str]:
        return line.split()


class Upper(Component):
    def run(self, word: str) -> str:
        return word.upper()


class Length(Component):
    async def run(self, text: str) -> int:
        return len(text)


class Join(Component):
    async def run(self, words: list[str], louder: str = "") -> str:
        return "-".join(words) + louder


class Flaky(Component):
    """Fails with the given errors, one per call, and then works."""

    errors: list[Exception]
    calls: int = 0

    async def run(self, line: str) -> str:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return line


class Recorder(Callback):
    def __init__(self) -> None:
        self.seen: list[tuple[str, str, int]] = []

    @override
    def on_start(self, event: Event) -> None:
        self.seen.append(("start", event.step, event.attempt))

    @override
    def on_success(self, event: Event) -> None:
        self.seen.append(("success", event.step, event.attempt))

    @override
    def on_retry(self, event: Event) -> None:
        self.seen.append(("retry", event.step, event.attempt))

    @override
    def on_error(self, event: Event) -> None:
        self.seen.append(("error", event.step, event.attempt))

    @override
    def on_finish(self, outcome: Outcome) -> None:
        self.seen.append(("finish", str(outcome.input), outcome.index))


def is_long(words: list[str]) -> bool:
    return len(words) > 1


def kind_of(line: str) -> Literal["a", "b"]:
    return "a" if line.startswith("a") else "b"


async def test_component_with_each_keeps_the_order_of_elements() -> None:
    split, upper, join = Split(out="parts"), Upper(each="parts", out="words"), Join()
    outcome = await Pipeline(split >> upper >> join).run("to be or not")
    assert outcome.all(upper) == ["TO", "BE", "OR", "NOT"]
    assert outcome[join] == "TO-BE-OR-NOT"
    assert outcome.data == {"line": "to be or not", "parts": ["to", "be", "or", "not"], "words": outcome.all(upper)}
    with pytest.raises(TypeError, match="use all"):
        _ = outcome[upper]


async def test_what_follows_a_branch_runs_after_every_way() -> None:
    split, join = Split(out="words"), Join()
    shout = Upper(inputs={"word": "line"}, out="louder")
    flow = Pipeline(split >> Branch(is_long, yes=shout, no=None) >> join)
    long, short = await flow.run("a b"), await flow.run("a")
    assert (long[join], short[join]) == ("a-bA B", "a")
    assert short.get(shout) is None
    with pytest.raises(KeyError, match="Upper> did not run"):
        _ = short[shout]


async def test_branch_may_come_first_and_contain_another() -> None:
    def is_short(line: str) -> bool:
        return len(line) < 3

    upper = Upper(inputs={"word": "line"})
    flow = Pipeline(Branch(kind_of, a=Branch(is_short, yes=upper, no=None), b=None))
    assert [outcome.get(upper) async for outcome in flow.stream(["ab", "abc", "ba"])] == ["AB", None, None]


async def test_chain_works_like_a_component_in_several_pipelines() -> None:
    upper, join = Upper(each="parts", out="words"), Join(out="text")
    shout = upper >> join
    split, length = Split(out="parts"), Length()
    assert (await Pipeline(split >> shout).run("a b"))[join] == "A-B"
    assert (await Pipeline(split >> shout >> length).run("a b"))[length] == 3


async def test_parts_in_a_list_run_side_by_side() -> None:
    met = asyncio.Barrier(2)

    class Meet(Component):
        async def run(self, line: str) -> str:
            _ = await met.wait()
            return line

    class Both(Component):
        async def run(self, first: str, second: str) -> str:
            return first + second

    both = Both()
    flow = Pipeline([Meet(out="first"), Meet(out="second")] >> both)
    async with asyncio.timeout(5):
        assert (await flow.run("x"))[both] == "xx"


async def test_failed_input_does_not_stop_others_and_order_is_kept() -> None:
    class Slow(Component):
        async def run(self, delay: int) -> int:
            for _ in range(delay):
                await asyncio.sleep(0)
            return 10 // delay

    slow = Slow()
    flow = Pipeline(slow, concurrency=2)
    outcomes = [outcome async for outcome in flow.stream([5, 0, 1, 2])]
    assert [outcome.input for outcome in outcomes] == [5, 0, 1, 2]
    assert [outcome.error is None for outcome in outcomes] == [True, False, True, True]
    with pytest.raises(StepError, match="Slow failed: ZeroDivisionError") as caught:
        _ = outcomes[1].get(slow)
    assert isinstance(caught.value.__cause__, ZeroDivisionError)


async def test_no_more_inputs_run_at_once_than_allowed_and_leaving_early_stops_them() -> None:
    active: set[int] = set()
    peak = 0

    class Work(Component):
        async def run(self, number: int) -> None:
            nonlocal peak
            active.add(number)
            peak = max(peak, len(active))
            try:
                await asyncio.sleep(0 if number == 0 else 60)
            finally:
                active.remove(number)

    flow = Pipeline(Work(), concurrency=3)
    stream = flow.stream(range(100))
    _ = await anext(stream)
    await asyncio.sleep(0)
    await stream.aclose()
    assert peak <= 3
    assert not active


async def test_step_limit_is_shared_by_all_inputs() -> None:
    active = peak = 0

    class Work(Component):
        async def run(self, word: str) -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return word

    flow = Pipeline(Split(out="words") >> Work(each="words", concurrency=2))
    assert all([outcome.error is None async for outcome in flow.stream(["a b c d"] * 5)])
    assert peak == 2


async def test_callbacks_hear_every_attempt() -> None:
    heard, node = Recorder(), Flaky([OverloadedError(429, "Full.")], retries=1)
    flow = QuickPipeline(node, callbacks=[heard])
    assert (await flow.run("x")).error is None
    assert heard.seen == [("start", "Flaky", 1), ("retry", "Flaky", 1), ("success", "Flaky", 1), ("finish", "x", 0)]


@pytest.mark.parametrize(
    ("error", "retry_on", "calls"),
    [
        (OverloadedError(429, "Full."), (), 3),
        (ValueError("bug"), (), 1),
        (ValueError("known to pass"), (ValueError,), 3),
    ],
    ids=["passing", "bug", "named by the author"],
)
async def test_only_passing_errors_are_retried(
    error: Exception, retry_on: tuple[type[Exception], ...], calls: int
) -> None:
    node = Flaky([error] * 9, retries=2, retry_on=retry_on)
    flow = QuickPipeline(node)
    assert (await flow.run("x")).error is not None
    assert node.calls == calls


class BusyClient(AsyncClient):
    """Its server is always full."""

    def __init__(self) -> None:
        self.requests: int = 0
        super().__init__("http://test")

    @override
    def _build_http(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self._refuse))

    def _refuse(self, request: httpx2.Request) -> httpx2.Response:
        self.requests += 1
        return httpx2.Response(429, headers={"Retry-After": "7"})

    @override
    async def _sleep(self, seconds: float) -> None:
        pass


@pytest.mark.parametrize(("retries", "requests"), [(3, 4), (0, 1), (None, 3)])
async def test_retries_of_step_and_client_do_not_multiply(retries: int | None, requests: int) -> None:
    class Ask(Component):
        client: AsyncClient

        async def run(self, line: str) -> object:
            return await self.client.infer("any", line)

    async with BusyClient() as client:
        flow = QuickPipeline(Ask(client, retries=retries))
        assert (await flow.run("x")).error is not None
        assert client.requests == requests
        # What the server asked for in Retry-After is respected.
        assert all(wait >= 7 for wait in getattr(flow, "waits", []))
        with pytest.raises(OverloadedError):
            _ = await client.infer("any", "x")
        assert client.requests == requests + 3


async def test_timeout_is_an_error_of_the_step() -> None:
    class Stuck(Component):
        async def run(self, line: str) -> None:
            await asyncio.sleep(60)

    flow = Pipeline(Stuck(timeout=0.001))
    assert "Stuck failed: TimeoutError: no result within 0.001 s" in str((await flow.run("x")).error)


async def test_broken_callback_does_not_break_the_pipeline() -> None:
    class Broken(Callback):
        @override
        def on_start(self, event: Event) -> None:
            raise RuntimeError

    flow = Pipeline(Split(), callbacks=[Broken()])
    assert (await flow.run("x")).error is None


def circle() -> Chain:
    first, second = Split(), Split()
    return first >> second >> first


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (circle, "circle"),
        (lambda: Split(out="words") >> Join(inputs={"words": "wrds"}), "several: 'line' .Split., 'wrds' .Join."),
        (lambda: Split() >> Branch(kind_of, a=Split(out="words"), b=None) >> Join(), "Join needs 'words'"),
        (lambda: Split(out="word") >> Upper(), "Upper takes word: str, but 'word' is list"),
        (lambda: [Split(out="words"), Split(out="words")], "Split 2 and Split can both run"),
        (lambda: [Split(out="words"), Join()], "Join needs 'words', but before it"),
        (lambda: Split(inputs={"lin": "x"}), "Split.run has no parameter lin"),
        (lambda: [], "not \\[\\]"),
    ],
    ids=["circle", "typo", "missing on one way", "type", "same name", "parallel", "unknown parameter", "empty"],
)
def test_mistake_is_found_when_the_pipeline_is_built(build: Callable[[], Chain], message: str) -> None:
    with pytest.raises(PipelineError, match=message):
        _ = Pipeline(build())


def test_branch_must_cover_what_the_function_returns() -> None:
    with pytest.raises(PipelineError, match="kind_of chooses between"):
        _ = Branch(kind_of, a=None)


def test_component_cannot_redefine_a_setting() -> None:
    with pytest.raises(TypeError, match="retries"):

        class Wrong(Component):
            retries = 3  # Would be ignored: the constructor sets it.

        _ = Wrong


async def test_component_may_inherit_from_another_and_have_its_own_constructor() -> None:
    class Louder(Upper):
        def __init__(self, sign: str, *, out: str) -> None:
            super().__init__(inputs={"word": "line"}, out=out)
            self.sign: str = sign

        @override
        def run(self, word: str) -> str:
            return super().run(word) + self.sign

    louder = Louder("!", out="text")
    assert (await Pipeline(louder).run("a"))[louder] == "A!"


def test_drawing_shows_components_and_ways() -> None:
    flow = Pipeline(Branch(kind_of, a=Upper(inputs={"word": "line"}), b=None))
    assert flow.draw().splitlines() == [
        "flowchart TD",
        '    start(["line"])',
        '    n1{"kind_of?"}',
        '    n2["<b>Upper</b>"]',
        "    start --> n1",
        '    n1 -- "a" --> n2',
        '    n1 -- "b" --> n1_b(["end"])',
    ]


@pytest.mark.parametrize(
    ("module", "allowed"),
    [(_pipeline_graph, {"_pipeline_run"}), (_pipeline_run, {"_pipeline_graph"})],
    ids=["graph", "run"],
)
def test_core_knows_nothing_of_anybatch(module: ModuleType, allowed: set[str]) -> None:
    tree = ast.parse(Path(str(module.__file__)).read_text(encoding="utf-8"))
    names = {name.name for node in ast.walk(tree) if isinstance(node, ast.Import) for name in node.names}
    names |= {node.module or "." for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    others = {name for name in names if name.split(".")[0] not in sys.stdlib_module_names}
    assert others == {f"anybatch_client.{name}" for name in allowed}
