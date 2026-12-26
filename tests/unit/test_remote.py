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
from server_modes import ServeHttp

import anybatch as ab
from anybatch.context import RemoteTiming
from anybatch.server.app import ServerSettings
from anybatch.server.backend import LocalBackend
from anybatch.server.metrics import ServerMetrics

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


@pytest.mark.parametrize(
    ("status", "error"),
    [
        (429, ab.OverloadedError),
        (502, ab.ModelUnavailableError),
        (503, ab.ModelUnavailableError),
        (504, ab.RequestTimeoutError),
        (500, ab.StageError),
        (400, ab.StageError),
    ],
)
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


async def test_server_that_is_down_is_a_passing_error(serve: Callable[[Handler], object]) -> None:
    def refuse(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    _ = serve(refuse)
    async with ab.Engine(Reader()) as engine:
        with pytest.raises(ab.ModelUnavailableError, match="'read' is unavailable"):
            _ = await engine.infer_many([png(3)])


async def test_calls_are_timed_also_when_the_request_fails(serve: Callable[[Handler], object]) -> None:
    left = 2

    def handle(request: httpx2.Request) -> httpx2.Response:
        nonlocal left
        left -= 1
        return answer(text="", lines=[]) if left >= 0 else httpx2.Response(500)

    _ = serve(handle)
    async with ab.Engine(Reader()) as engine:
        request = engine.new_request()
        with pytest.raises(ab.StageError):
            _ = await engine.infer_many([png(3)], request=request)
    assert request.has_reached_model
    assert request.remotes["read"].calls == 3
    assert request.remotes["read"].seconds > 0


def test_calls_at_the_same_time_count_once() -> None:
    timing = RemoteTiming()
    timing.begin(1.0)
    timing.begin(2.0)
    timing.end(3.0)
    timing.end(5.0)
    timing.begin(10.0)
    timing.end(11.0)
    assert (timing.calls, timing.seconds) == (3, 5.0)


async def test_response_shows_the_wait_and_that_a_model_is_down(
    serve: Callable[[Handler], object], serve_http: ServeHttp
) -> None:
    is_up = True

    def handle(request: httpx2.Request) -> httpx2.Response:
        return answer(text="milk", lines=[]) if is_up else httpx2.Response(503)

    _ = serve(handle)
    settings = ServerSettings(model_name="toy")
    async with serve_http(LocalBackend(ab.Engine(Reader()), ServerMetrics()), settings) as client:
        good = await client.post("/v1/reader", files={"file": png(3)})
        is_up = False
        bad = await client.post("/v1/reader", files={"file": png(3)})
    assert good.json()["data"][0]["output"] == ["milk"] * 3
    assert good.json()["timings"]["remote_ms"].keys() == {"read"}
    assert bad.status_code == 503
    assert bad.json()["error"]["message"] == "The model behind 'read' is unavailable; retry later."
