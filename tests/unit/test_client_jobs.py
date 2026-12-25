"""Background jobs in the Python client, mostly against the real application."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, override

import anybatch_client as ac
import httpx2
import pytest
from anybatch_client import AsyncClient, Client

from anybatch import Engine, InvalidInputError, Model, batched
from anybatch.server.app import ServerSettings, create_app
from anybatch.server.metrics import ServerMetrics
from anybatch.server.sqlite_jobs import SqliteJobStore


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Total(Model[list[float]]):
    task = "predict"

    @batched(max_wait_ms=0)
    def forward(self, rows: list[list[float]]) -> list[float]:
        if any(not row for row in rows):
            raise InvalidInputError("The row is empty.")
        return [sum(row) for row in rows]


class Embedder(Model[str]):
    task = "embeddings"

    @batched(max_wait_ms=0)
    def forward(self, texts: list[str]) -> list[dict[str, list[float]]]:
        return [{"embedding": [float(len(text))]} for text in texts]


class AppClient(AsyncClient):
    """Talks to a server application in the same process."""

    def __init__(self, app: httpx2.ASGITransport) -> None:
        # _build_http runs inside the base constructor.
        self.app: httpx2.ASGITransport = app
        super().__init__("http://test")

    @override
    def _build_http(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=self.app)


class FakeServerClient(Client):
    """Gets prepared answers and records its requests and waits."""

    def __init__(self, *answers: httpx2.Response | httpx2.TransportError) -> None:
        self.answers: list[httpx2.Response | httpx2.TransportError] = list(answers)
        self.requests: list[httpx2.Request] = []
        self.waits: list[float] = []
        super().__init__("http://test")

    def _answer(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, httpx2.TransportError):
            raise answer
        return answer

    @override
    def _build_http(self) -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(self._answer))

    @override
    def _sleep(self, seconds: float) -> None:
        self.waits.append(seconds)


def job(status: str, code: int = 200, **fields: object) -> httpx2.Response:
    finished = None if status in ("queued", "in_progress") else 9
    progress = {"total": 1, "completed": int(status == "completed"), "failed": 0}
    head = {"id": "ocr-1", "object": "job", "created": 5, "finished": finished, "model": "toy", "status": status}
    return httpx2.Response(code, json={**head, "progress": progress, **fields})


@asynccontextmanager
async def serving(directory: Path, model: Model[Any] | None = None) -> AsyncGenerator[AsyncClient, None]:
    app = create_app(
        Engine(model or Total()), ServerSettings(model_name="toy"), ServerMetrics(), SqliteJobStore(directory, "toy")
    )
    async with app.router.lifespan_context(app), AppClient(httpx2.ASGITransport(app)) as client:
        yield client


@pytest.mark.anyio
async def test_job_returns_results_and_errors_by_position(tmp_path: Path) -> None:
    async with serving(tmp_path) as client:
        submitted = await client.submit("predict", [[1, 2], [], [3, 4]])
        outcome = await submitted.wait(timeout=10)
        found = await client.job(submitted.id, result_type=ac.PredictResult)
        await found.cancel()
        again = await found.wait()
    assert outcome.status == "completed"
    assert [result and result.output for result in outcome.results] == [3, None, 7]
    assert outcome.errors.keys() == {1}
    assert (outcome.errors[1].message, outcome.errors[1].code) == ("The row is empty.", 400)
    assert again == outcome


@pytest.mark.anyio
async def test_embeddings_job_is_typed(tmp_path: Path) -> None:
    async with serving(tmp_path, Embedder()) as client:
        outcome = await (await client.submit("embeddings", ["ab", "abc"])).wait(timeout=10)
    assert [result and result.embedding for result in outcome.results] == [[2], [3]]


@pytest.mark.anyio
async def test_unknown_job_and_wrong_parameter_are_errors(tmp_path: Path) -> None:
    async with serving(tmp_path) as client:
        with pytest.raises(ac.NotFoundError, match="no job"):
            _ = await client.job("predict-0")
        with pytest.raises(ac.BadRequestError, match="top_k"):
            _ = await client.submit("predict", [[1]], top_k=3)


def test_waiting_polls_less_and_less_often(tmp_path: Path) -> None:
    path = tmp_path / "page.png"
    _ = path.write_bytes(b"pixels")
    done = job("completed", data=[{"index": 0, "object": "ocr", "text": "Hi", "lines": []}], usage={"inputs": 1})
    with FakeServerClient(job("queued", 202), *[job("in_progress")] * 9, done) as client:
        submitted = client.submit("ocr", [str(path)], min_score=0.5)
        assert (submitted.id, submitted.status, submitted.is_finished) == ("ocr-1", "queued", False)
        (result,) = submitted.wait().results
    assert result is not None and result.text == "Hi"
    assert b"pixels" in client.requests[0].content
    assert b'name="background"\r\n\r\ntrue' in client.requests[0].content
    assert client.waits[:2] == [0.5, 0.75]
    assert client.waits[-1] == 10


def test_waiting_ends_at_the_timeout() -> None:
    with FakeServerClient(job("queued", 202), job("queued")) as client:
        submitted = client.submit("echo", ["a"])
        with pytest.raises(TimeoutError, match="ocr-1 is not finished"):
            _ = submitted.wait(timeout=0)


def test_job_is_not_sent_twice_when_it_may_have_arrived() -> None:
    refused = httpx2.ConnectError("refused")
    with FakeServerClient(refused, job("queued", 202)) as client:
        assert client.submit("echo", ["a"]).status == "queued"
    with FakeServerClient(httpx2.ReadError("reset")) as client, pytest.raises(ac.APIConnectionError):
        _ = client.submit("echo", ["a"])
    assert len(client.requests) == 1
