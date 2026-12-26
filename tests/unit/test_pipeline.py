"""Pipelines of the client: order, branches, retries, and mistakes found early."""

# pyright: reportUnusedExpression=false
# An arrow between steps, a >> b, is a statement here.

import asyncio
from collections.abc import Callable
from typing import Literal, override

import httpx2
import pytest
from anybatch_client import AsyncClient, OverloadedError
from anybatch_client.pipeline import Branch, Callback, Event, Node, Outcome, Pipeline, PipelineError, StepError

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class QuickPipeline[InputT](Pipeline[InputT]):
    """Records the waits before retries instead of sleeping."""

    waits: list[float]

    @override
    async def _sleep(self, seconds: float) -> None:
        self.waits = [*getattr(self, "waits", []), seconds]


class Split(Node):
    async def run(self, line: str) -> list[str]:
        return line.split()


class Upper(Node):
    def run(self, word: str) -> str:
        return word.upper()


class Join(Node):
    async def run(self, words: list[str], louder: str = "") -> str:
        return "-".join(words) + louder


class Flaky(Node):
    """Fails with the given errors, one per call, and then works."""

    def __init__(self, *errors: Exception) -> None:
        self.errors: list[Exception] = list(errors)
        self.calls: int = 0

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
    def on_finish(self, outcome: Outcome[object]) -> None:
        self.seen.append(("finish", str(outcome.input), outcome.index))


def is_long(words: list[str]) -> bool:
    return len(words) > 1


def kind_of(line: str) -> Literal["a", "b"]:
    return "a" if line.startswith("a") else "b"


async def test_step_with_each_keeps_the_order_of_elements() -> None:
    flow = Pipeline("line", str)
    split = flow.add(Split(), out="parts")
    upper = flow.add(Upper(), each="parts", out="words")
    join = flow.add(Join())
    flow.start >> split >> upper >> join
    outcome = await flow.run("to be or not")
    assert outcome[upper] == ["TO", "BE", "OR", "NOT"]
    assert outcome[join] == "TO-BE-OR-NOT"
    assert outcome.data == {"line": "to be or not", "parts": ["to", "be", "or", "not"], "words": outcome[upper]}


async def test_branches_meet_again_and_a_missing_value_keeps_its_default() -> None:
    flow = Pipeline("line", str)
    split = flow.add(Split(), out="words")
    shout = flow.add(Upper(), inputs={"word": "line"}, out="louder")
    join = flow.add(Join())
    flow.start >> split
    split >> Branch(is_long, yes=shout, no=join)
    shout >> join
    long, short = await flow.run("a b"), await flow.run("a")
    assert (long[join], short[join]) == ("a-bA B", "a")
    assert short.get(shout) is None
    with pytest.raises(KeyError, match="Upper did not run"):
        _ = short[shout]


async def test_branch_may_end_the_pipeline() -> None:
    flow = Pipeline("line", str)
    upper = flow.add(Upper(), inputs={"word": "line"})
    flow.start >> Branch(kind_of, a=upper, b=None)
    assert [outcome.get(upper) async for outcome in flow.stream(["ab", "ba"])] == ["AB", None]


async def test_failed_input_does_not_stop_others_and_order_is_kept() -> None:
    class Slow(Node):
        async def run(self, delay: int) -> int:
            for _ in range(delay):
                await asyncio.sleep(0)
            return 10 // delay

    flow = Pipeline("delay", int, concurrency=2)
    slow = flow.add(Slow())
    flow.start >> slow
    outcomes = [outcome async for outcome in flow.stream([5, 0, 1, 2])]
    assert [outcome.input for outcome in outcomes] == [5, 0, 1, 2]
    assert [outcome.error is None for outcome in outcomes] == [True, False, True, True]
    with pytest.raises(StepError, match="Slow failed: ZeroDivisionError") as caught:
        _ = outcomes[1].get(slow)
    assert isinstance(caught.value.__cause__, ZeroDivisionError)


async def test_no_more_inputs_run_at_once_than_allowed_and_leaving_early_stops_them() -> None:
    active: set[int] = set()
    peak = 0

    class Work(Node):
        async def run(self, number: int) -> None:
            nonlocal peak
            active.add(number)
            peak = max(peak, len(active))
            try:
                await asyncio.sleep(0 if number == 0 else 60)
            finally:
                active.remove(number)

    flow = Pipeline("number", int, concurrency=3)
    flow.start >> flow.add(Work())
    stream = flow.stream(range(100))
    _ = await anext(stream)
    await asyncio.sleep(0)
    await stream.aclose()
    assert peak <= 3
    assert not active


async def test_step_limit_is_shared_by_all_inputs() -> None:
    active = peak = 0

    class Work(Node):
        async def run(self, word: str) -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return word

    flow = Pipeline("line", str)
    flow.start >> flow.add(Split(), out="words") >> flow.add(Work(), each="words", concurrency=2)
    assert all([outcome.error is None async for outcome in flow.stream(["a b c d"] * 5)])
    assert peak == 2


async def test_callbacks_hear_every_attempt() -> None:
    heard, node = Recorder(), Flaky(OverloadedError(429, "Full."))
    flow = QuickPipeline("line", str, callbacks=[heard])
    flow.start >> flow.add(node, retries=1)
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
    node = Flaky(*[error] * 9)
    flow = QuickPipeline("line", str)
    flow.start >> flow.add(node, retries=2, retry_on=retry_on)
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
    class Ask(Node):
        def __init__(self, client: AsyncClient) -> None:
            self.client: AsyncClient = client

        async def run(self, line: str) -> object:
            return await self.client.infer("any", line)

    async with BusyClient() as client:
        flow = QuickPipeline("line", str)
        flow.start >> flow.add(Ask(client), retries=retries)
        assert (await flow.run("x")).error is not None
        assert client.requests == requests
        # What the server asked for in Retry-After is respected.
        assert all(wait >= 7 for wait in getattr(flow, "waits", []))
        with pytest.raises(OverloadedError):
            _ = await client.infer("any", "x")
        assert client.requests == requests + 3


async def test_timeout_is_an_error_of_the_step() -> None:
    class Stuck(Node):
        async def run(self, line: str) -> None:
            await asyncio.sleep(60)

    flow = Pipeline("line", str)
    flow.start >> flow.add(Stuck(), timeout=0.001)
    assert "Stuck failed: TimeoutError: no result within 0.001 s" in str((await flow.run("x")).error)


async def test_broken_callback_does_not_break_the_pipeline() -> None:
    class Broken(Callback):
        @override
        def on_start(self, event: Event) -> None:
            raise RuntimeError

    flow = Pipeline("line", str, callbacks=[Broken()])
    flow.start >> flow.add(Split())
    assert (await flow.run("x")).error is None


def lonely(flow: Pipeline[str]) -> None:
    _ = flow.add(Split())


def circle(flow: Pipeline[str]) -> None:
    first, second = flow.add(Split()), flow.add(Split())
    flow.start >> first >> second >> first


def missing(flow: Pipeline[str]) -> None:
    flow.start >> flow.add(Upper())


def missing_on_one_branch(flow: Pipeline[str]) -> None:
    split, join = flow.add(Split(), out="words"), flow.add(Join())
    flow.start >> Branch(kind_of, a=split, b=join)
    split >> join


def wrong_type(flow: Pipeline[str]) -> None:
    flow.start >> flow.add(Split(), out="word") >> flow.add(Upper())


def same_name(flow: Pipeline[str]) -> None:
    flow.start >> flow.add(Split(), out="words")
    flow.start >> flow.add(Split(), out="words")


def result_of_a_parallel_step(flow: Pipeline[str]) -> None:
    flow.start >> flow.add(Split(), out="words")
    flow.start >> flow.add(Join())


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lonely, "No arrow leads to Split"),
        (circle, "circle"),
        (missing, "Upper needs 'word', but before it there are only: line"),
        (missing_on_one_branch, "Join needs 'words'"),
        (wrong_type, "Upper takes word: str, but 'word' is list"),
        (same_name, "Split and Split 2 can both run"),
        (result_of_a_parallel_step, "Join needs 'words'"),
    ],
)
def test_mistake_is_found_before_the_start(build: Callable[[Pipeline[str]], None], message: str) -> None:
    flow = Pipeline("line", str)
    build(flow)
    with pytest.raises(PipelineError, match=message):
        flow.check()


def test_branches_must_cover_what_the_function_returns() -> None:
    with pytest.raises(PipelineError, match="kind_of chooses between"):
        _ = Branch(kind_of, a=None)


def test_drawing_shows_steps_and_branches() -> None:
    flow = Pipeline("line", str)
    upper = flow.add(Upper(), inputs={"word": "line"})
    flow.start >> Branch(kind_of, a=upper, b=None)
    assert flow.draw().splitlines()[2:] == [
        '    s1["<b>Upper</b>"]',
        '    b1{"kind_of?"}',
        "    start --> b1",
        '    b1 -- "a" --> s1',
        '    b1 -- "b" --> e1_b(["end"])',
    ]
