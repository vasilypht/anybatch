"""Models that call models on other servers."""

import asyncio
import io
from collections.abc import Callable
from typing import override

import anybatch_client
import httpx2
import numpy as np
import pytest
from PIL import Image as PilImage

import anybatch as ab

pytestmark = pytest.mark.anyio
type Handler = Callable[[httpx2.Request], httpx2.Response]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def serve(monkeypatch: pytest.MonkeyPatch) -> Callable[[Handler], list[httpx2.AsyncClient]]:
    """Answer the requests of all clients with a function; returns the clients made."""

    def install(handler: Handler) -> list[httpx2.AsyncClient]:
        made: list[httpx2.AsyncClient] = []

        def build(self: anybatch_client.AsyncClient) -> httpx2.AsyncClient:
            made.append(httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))
            return made[-1]

        async def sleep(self: anybatch_client.AsyncClient, seconds: float) -> None:
            pass

        monkeypatch.setattr(anybatch_client.AsyncClient, "_build_http", build)
        monkeypatch.setattr(anybatch_client.AsyncClient, "_sleep", sleep)
        return made

    return install


def answer(**result: object) -> httpx2.Response:
    timings = {"decode_ms": 0, "queue_ms": 0, "infer_ms": 0, "total_ms": 0}
    head = {"id": "r", "created": 1, "model": "toy", "usage": {"inputs": 1}, "timings": timings}
    return httpx2.Response(200, json={**head, "data": [result]})


class Reader(ab.Model):
    task = "reader"
    read = ab.use("http://ocr", "ocr", max_concurrency=2)

    @override
    async def run(self, photo: ab.ImageFile, params: ab.Params) -> list[str]:
        whole = await self.read(photo, min_score=0.5)
        parts = await self.read.map([photo.pixels[:1], photo.pixels[1:]])
        return [whole.text, *(part.text for part in parts)]


def png(height: int) -> bytes:
    file = io.BytesIO()
    PilImage.fromarray(np.arange(height * 2 * 3, dtype=np.uint8).reshape(height, 2, 3)).save(file, "PNG")
    return file.getvalue()


async def test_file_is_sent_unchanged_and_crops_without_loss(serve: Callable[[Handler], object]) -> None:
    bodies: list[bytes] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.url == "http://ocr/v1/ocr"
        bodies.append(request.content)
        return answer(text=str(len(bodies)), lines=[])

    _ = serve(handle)
    photo = png(3)
    async with ab.Engine(Reader()) as engine:
        result = await engine.infer_many([photo])
    assert result == [["1", "2", "3"]]
    assert photo in bodies[0]
    assert b"min_score" in bodies[0]
    heights: list[int] = []
    for body in bodies[1:]:
        with PilImage.open(io.BytesIO(body[body.index(b"\x89PNG") :])) as image:
            heights.append(image.height)
    assert sorted(heights) == [1, 2]


@pytest.mark.parametrize(("status", "error"), [(429, ab.OverloadedError), (500, ab.StageError), (400, ab.StageError)])
async def test_failure_of_a_server_becomes_an_error_of_the_engine(
    serve: Callable[[Handler], object], status: int, error: type[Exception]
) -> None:
    _ = serve(lambda _: httpx2.Response(status, json={"error": {"message": "Because."}}))
    async with ab.Engine(Reader()) as engine:
        with pytest.raises(error, match="read"):
            _ = await engine.infer_many([png(3)])


async def test_requests_to_one_server_are_limited_over_all_inputs(serve: Callable[[Handler], object]) -> None:
    active = peak = 0

    class Transport(httpx2.AsyncBaseTransport):
        @override
        async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0)
            active -= 1
            return answer(text="", lines=[])

    made = serve(lambda _: answer())
    async with ab.Engine(Reader()) as engine:
        assert isinstance(made, list)
        made[0]._transport = Transport()
        _ = await engine.infer_many([png(3)] * 5)
    assert peak == 2


async def test_task_is_asked_once_and_connections_are_closed(serve: Callable[[Handler], object]) -> None:
    paths: list[str] = []

    class Any(ab.Model):
        task = "any"
        other = ab.use("http://other")

        @override
        async def run(self, item: int, params: ab.Params) -> object:
            return (await self.other(item)).output

    def handle(request: httpx2.Request) -> httpx2.Response:
        paths.append(request.url.path)
        if request.method == "GET":
            return httpx2.Response(200, json={"data": [{"id": "m", "task": "predict"}]})
        return answer(output=7)

    made = serve(handle)
    async with ab.Engine(Any()) as engine:
        assert await engine.infer_many([1]) == [7]
        assert await engine.infer_many([2]) == [7]
    assert paths == ["/v1/models", "/v1/predict", "/v1/predict"]
    assert isinstance(made, list)
    assert made[0].is_closed


async def test_call_outside_an_engine_is_explained() -> None:
    with pytest.raises(RuntimeError, match="'read' can be called only while"):
        _ = await Reader().read("x")
