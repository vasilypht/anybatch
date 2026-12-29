"""The Python client: what it sends, what it returns, and when it repeats."""

import base64
import inspect
import io
import json
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, override

import anybatch_client as ac
import httpx2
import numpy as np
import pytest
from anybatch_client import AsyncClient, Client, Result
from PIL import Image as PilImage

from anybatch import Engine, Image, Model, Params, batched
from anybatch.server.app import ServerSettings, create_app
from anybatch.server.auth import SharedKey
from anybatch.server.metrics import ServerMetrics

type Handler = Callable[[httpx2.Request], httpx2.Response]
BOX = {"label": "cat", "label_id": 3, "score": 0.9, "box": [1, 2, 3.5, 4]}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def answer(*entries: Mapping[str, object]) -> httpx2.Response:
    data = [{"index": index, "object": "any", **entry} for index, entry in enumerate(entries)]
    timings = {"decode_ms": 1.5, "queue_ms": 2, "infer_ms": 3, "total_ms": 7}
    head = {"id": "req-1", "object": "list", "created": 5, "model": "toy", "usage": {"inputs": len(data)}}
    return httpx2.Response(200, json={**head, "data": data, "timings": timings})


def failure(status: int, headers: Mapping[str, str] | None = None) -> httpx2.Response:
    return httpx2.Response(
        status, json={"error": {"message": "Because.", "type": "x", "code": status}}, headers=headers
    )


class FakeServerClient(Client):
    """Talks to a function and records its waits instead of sleeping."""

    def __init__(self, handler: Handler, *, api_key: str | None = None, max_retries: int = 2) -> None:
        # _build_http runs inside the base constructor.
        self.handler: Handler = handler
        self.waits: list[float] = []
        super().__init__("http://test/", api_key=api_key, max_retries=max_retries)

    @override
    def _build_http(self) -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(self.handler), headers=self._headers)

    @override
    def _sleep(self, seconds: float) -> None:
        self.waits.append(seconds)


class AppClient(AsyncClient):
    """Talks to a real server application in the same process."""

    def __init__(self, app: httpx2.ASGITransport, api_key: str | None = None) -> None:
        self.app: httpx2.ASGITransport = app
        super().__init__("http://test", api_key=api_key)

    @override
    def _build_http(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=self.app, headers=self._headers)


def recorder(requests: list[httpx2.Request], response: httpx2.Response) -> Handler:
    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return response

    return handle


# What is sent


def test_string_is_a_path_for_image_tasks_and_text_elsewhere(tmp_path: Path) -> None:
    path = tmp_path / "secret-name.jpg"
    _ = path.write_bytes(b"pixels")
    requests: list[httpx2.Request] = []
    with FakeServerClient(recorder(requests, answer({"text": "", "lines": []}))) as client:
        _ = client.ocr(str(path))
        _ = client.infer("ocr", str(path))
    assert requests[0].headers["content-type"].startswith("multipart/form-data")
    assert b"pixels" in requests[0].content
    assert b"secret-name" not in requests[0].content
    assert json.loads(requests[1].content) == {"input": [str(path)]}


def test_recording_is_uploaded_and_its_times_are_typed() -> None:
    segment = {"start": 0.5, "end": 1.0, "text": "Hi.", "words": [{"word": "Hi.", "start": 0.6, "end": 0.9}]}
    requests: list[httpx2.Request] = []
    reply = answer({"text": "Hi.", "duration": 1.5, "segments": [segment]})
    with FakeServerClient(recorder(requests, reply)) as client:
        result = client.transcribe(b"sound", word_timestamps=True)
    assert b"sound" in requests[0].content and b"word_timestamps" in requests[0].content
    assert result.segments[0].words is not None
    assert (result.duration, result.segments[0].words[0].end) == (1.5, 0.9)


def test_single_row_is_sent_as_a_list_of_one() -> None:
    requests: list[httpx2.Request] = []
    with FakeServerClient(recorder(requests, answer({"output": 1.5}))) as client:
        assert client.predict(np.array([5.1, 3.5])).output == 1.5
    assert json.loads(requests[0].content) == {"input": [[5.1, 3.5]]}
    assert requests[0].url == "http://test/v1/predict"


def test_missing_file_raises_the_usual_error() -> None:
    with FakeServerClient(lambda _: answer()) as client, pytest.raises(FileNotFoundError):
        _ = client.detect("no-such-file.jpg")


@pytest.mark.parametrize(
    ("call", "error", "message"),
    [
        (lambda client: client.detect_many("photo.jpg"), TypeError, "without _many"),
        (lambda client: client.classify_many("text"), TypeError, "without _many"),
        (lambda client: client.classify_many([]), ValueError, "empty"),
        (lambda client: client.classify_many([b"file", "text"]), TypeError, "mix"),
        (lambda client: client.infer("x", 1, model="other"), ValueError, "model"),
        (lambda client: client.classify(object()), TypeError, "type object"),
    ],
    ids=["path-for-list", "text-for-list", "no-inputs", "mixed", "reserved-name", "not-json"],
)
def test_wrong_call_is_explained_without_a_request(
    call: Callable[[Client], object], error: type[Exception], message: str
) -> None:
    requests: list[httpx2.Request] = []
    with FakeServerClient(recorder(requests, answer())) as client, pytest.raises(error, match=message):
        _ = call(client)
    assert requests == []


@pytest.mark.parametrize("url", ["localhost:8000", "ftp://host", ""])
def test_wrong_address_is_refused(url: str) -> None:
    with pytest.raises(ValueError, match="http://host:port"):
        _ = Client(url)


# What is returned


def test_result_has_typed_fields_and_response_details() -> None:
    entry = {"width": 10, "height": 20, "detections": [BOX], "new_field": 1}
    with FakeServerClient(lambda _: answer(entry, entry)) as client:
        first, second = client.detect_many([b"1", b"2"])
    assert first.detections[0].label == "cat"
    assert first.detections[0].box == (1, 2, 3.5, 4)
    assert first.model_extra == {"new_field": 1}
    assert first.response is second.response
    assert (first.response.id, first.response.usage.inputs, first.response.timings.queue_ms) == ("req-1", 2, 2)


def test_entities_are_typed() -> None:
    entity = {"label": "PER", "score": 0.9, "text": "Анна", "start": 2, "end": 6}
    with FakeServerClient(lambda _: answer({"entities": [entity]})) as client:
        result = client.ner("я Анна", aggregation="first")
    assert result.entities == [ac.Entity(label="PER", score=0.9, text="Анна", start=2, end=6)]


def test_ranking_is_typed() -> None:
    requests: list[httpx2.Request] = []
    best = {"index": 1, "relevance_score": 0.9, "document": {"text": "b"}}
    with FakeServerClient(recorder(requests, answer({"results": [best]}))) as client:
        result = client.rerank("q", ["a", "b"], top_n=1, return_documents=True)
    assert json.loads(requests[0].content) == {
        "input": [{"query": "q", "documents": ["a", "b"]}],
        "top_n": 1,
        "return_documents": True,
    }
    assert result.results == [ac.RankedDocument(index=1, relevance_score=0.9, document=ac.RankedText(text="b"))]


def test_embeddings_carry_tokens() -> None:
    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/embeddings"
        assert json.loads(request.content) == {
            "input": ["a", "b"],
            "truncate": True,
            "encoding_format": "base64",
        }
        body = answer({"embedding": [0.5, 1]}, {"embedding": [1, 0]}).json()
        body["usage"] |= {"prompt_tokens": 6, "total_tokens": 6}
        return httpx2.Response(200, json=body)

    with FakeServerClient(reply) as client:
        first, _ = client.embeddings_many(["a", "b"], truncate=True)
    assert first.embedding == [0.5, 1]
    assert first.response.usage.prompt_tokens == 6


def test_base64_vector_becomes_the_same_numbers() -> None:
    vector = np.array([0.1, -2.5, 3e-8], dtype="<f4")
    encoded = base64.b64encode(vector.tobytes()).decode()
    with FakeServerClient(lambda _: answer({"embedding": encoded})) as client:
        assert client.embeddings("a").embedding == vector.tolist()


@pytest.mark.parametrize("encoded", ["not base64!", "AAAA"], ids=["alphabet", "cut-number"])
def test_broken_base64_vector_is_an_invalid_answer(encoded: str) -> None:
    with (
        FakeServerClient(lambda _: answer({"embedding": encoded})) as client,
        pytest.raises(ac.InvalidResponseError, match="embedding"),
    ):
        _ = client.embeddings("a")


def test_model_without_base64_is_asked_for_it_only_once() -> None:
    bodies: list[dict[str, object]] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        if "encoding_format" in bodies[-1]:
            message = "Invalid parameters: encoding_format: Extra inputs are not permitted"
            return httpx2.Response(400, json={"error": {"message": message}})
        return answer({"embedding": [1, 0]})

    with FakeServerClient(reply) as client:
        assert client.embeddings("a").embedding == client.embeddings("b").embedding == [1, 0]
    assert bodies == [{"input": ["a"], "encoding_format": "base64"}, {"input": ["a"]}, {"input": ["b"]}]


def test_other_refusal_of_embeddings_is_not_repeated() -> None:
    requests: list[httpx2.Request] = []
    with FakeServerClient(recorder(requests, failure(400))) as client, pytest.raises(ac.BadRequestError):
        _ = client.embeddings("a")
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("mask", "kind"),
    [
        ({"format": "polygon", "points": [[[1, 2], [3, 4], [5, 6]]]}, ac.PolygonMask),
        ({"format": "rle", "size": [2, 2], "counts": [1, 3]}, ac.RleMask),
    ],
    ids=["polygon", "rle"],
)
def test_mask_has_the_type_of_its_format(mask: dict[str, object], kind: type[object]) -> None:
    entry = {"width": 2, "height": 2, "detections": [{**BOX, "mask": mask}]}
    with FakeServerClient(lambda _: answer(entry)) as client:
        assert isinstance(client.segment(b"1").detections[0].mask, kind)


def test_unexpected_answer_names_the_field_but_not_its_value() -> None:
    entry = {"text": "private", "lines": ["private"]}
    with FakeServerClient(lambda _: answer(entry)) as client:
        with pytest.raises(ac.InvalidResponseError, match=r"lines\.0.*infer") as caught:
            _ = client.ocr(b"1")
        assert "private" not in str(caught.value)
        with pytest.raises(ac.InvalidResponseError, match="1 results for 2 inputs"):
            _ = client.infer_many("ocr", ["a", "b"])


# Errors and retries


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, ac.BadRequestError),
        (401, ac.AuthenticationError),
        (403, ac.PermissionDeniedError),
        (404, ac.NotFoundError),
        (413, ac.BadRequestError),
        (500, ac.ServerError),
        (504, ac.ServerError),
    ],
)
def test_status_becomes_an_error_and_is_not_repeated(status: int, kind: type[ac.APIStatusError]) -> None:
    requests: list[httpx2.Request] = []
    with (
        FakeServerClient(recorder(requests, failure(status))) as client,
        pytest.raises(kind, match="Because.") as caught,
    ):
        _ = client.predict(1)
    assert caught.value.status == status
    assert len(requests) == 1


@pytest.mark.parametrize("status", [429, 503])
def test_passing_error_is_repeated_after_the_time_the_server_asks_for(status: int) -> None:
    responses = [failure(status, {"Retry-After": "4"}), failure(status), answer({"output": 1})]
    with FakeServerClient(lambda _: responses.pop(0)) as client:
        assert client.predict(b"file").output == 1
    assert 4 <= client.waits[0] <= 6
    assert 1 <= client.waits[1] <= 1.5


@pytest.mark.parametrize("retries", [0, 2])
def test_retries_end_and_can_be_turned_off(retries: int) -> None:
    requests: list[httpx2.Request] = []
    with (
        FakeServerClient(recorder(requests, failure(429)), max_retries=retries) as client,
        pytest.raises(ac.OverloadedError),
    ):
        _ = client.predict(1)
    assert len(requests) == retries + 1


@pytest.mark.parametrize(
    ("error", "kind", "attempts"),
    [
        (httpx2.ConnectError("refused"), ac.APIConnectionError, 3),
        (httpx2.RemoteProtocolError("closed"), ac.APIConnectionError, 3),
        (httpx2.ReadTimeout("slow"), ac.APITimeoutError, 1),
    ],
    ids=["refused", "closed", "timeout"],
)
def test_broken_connection_is_repeated_but_a_timeout_is_not(
    error: httpx2.TransportError, kind: type[Exception], attempts: int
) -> None:
    requests: list[httpx2.Request] = []

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        raise error

    with FakeServerClient(handle) as client, pytest.raises(kind, match="http://test"):
        _ = client.predict(1)
    assert len(requests) == attempts


# With the real server application


class PaintParams(Params):
    shift: float = 0
    exact: bool = False
    labels: list[int] | None = None
    mode: Literal["a", "b"] = "a"


class Paint(Model[Image, PaintParams]):
    task = "paint"

    @batched(max_batch_size=8, max_wait_ms=20)
    def forward(self, images: list[Image]) -> list[int]:
        return [int(image[0, 0, 0]) for image in images]

    @override
    async def run(self, item: Image, params: PaintParams) -> dict[str, object]:
        return {"red": await self.forward(item) + params.shift, "params": params.model_dump()}


class Total(Model[list[float]]):
    task = "predict"

    @batched(max_wait_ms=0)
    def forward(self, rows: list[list[float]]) -> list[float]:
        return [sum(row) for row in rows]


class Lengths(Model[str]):
    """Embeddings of a user's own model, without parameters."""

    task = "embeddings"

    @batched(max_wait_ms=0)
    def forward(self, texts: list[str]) -> list[dict[str, list[float]]]:
        return [{"embedding": [float(len(text))]} for text in texts]


class Painted(Result):
    red: float
    params: dict[str, object]


@asynccontextmanager
async def serving[InputT, ParamsT: Params](
    model: Model[InputT, ParamsT], *, server_key: str | None = None, api_key: str | None = None
) -> AsyncGenerator[AsyncClient, None]:
    authenticator = SharedKey(server_key) if server_key else None
    app = create_app(Engine(model), ServerSettings(model_name="toy", authenticator=authenticator), ServerMetrics())
    async with app.router.lifespan_context(app), AppClient(httpx2.ASGITransport(app), api_key) as client:
        yield client


def picture(red: int) -> bytes:
    buffer = io.BytesIO()
    PilImage.new("RGB", (1, 1), (red, 0, 0)).save(buffer, "PNG")
    return buffer.getvalue()


@pytest.mark.anyio
async def test_files_and_parameters_of_every_type_reach_the_model(tmp_path: Path) -> None:
    path = tmp_path / "a.png"
    _ = path.write_bytes(picture(10))
    async with serving(Paint()) as client:
        results = await client.infer_many(
            "paint", [path, picture(20)], result_type=Painted, shift=0.5, exact=True, labels=[7], mode="b"
        )
    assert [result.red for result in results] == [10.5, 20.5]
    assert results[0].params == {"shift": 0.5, "exact": True, "labels": [7], "mode": "b"}
    assert results[0].response.usage.inputs == 2


@pytest.mark.anyio
async def test_one_row_and_several_rows_are_told_apart() -> None:
    async with serving(Total()) as client:
        assert (await client.predict([1, 2])).output == 3
        assert [result.output for result in await client.predict_many([[1, 2], [3, 4]])] == [3, 7]


@pytest.mark.anyio
async def test_server_errors_reach_the_caller() -> None:
    async with serving(Total()) as client:
        with pytest.raises(ac.BadRequestError, match="number"):
            _ = await client.predict(["x"])
        with pytest.raises(ac.NotFoundError, match=r"no /v1/detect; models\(\)"):
            _ = await client.detect(b"file")


@pytest.mark.anyio
async def test_model_without_base64_answers_with_numbers() -> None:
    async with serving(Lengths()) as client:
        assert (await client.embeddings("ab")).embedding == [2.0]
        assert [result.embedding for result in await client.embeddings_many(["a", "abc"])] == [[1.0], [3.0]]


@pytest.mark.anyio
async def test_key_opens_a_protected_server() -> None:
    async with serving(Total(), server_key="k", api_key="k") as client:
        assert [(model.id, model.task) for model in await client.models()] == [("toy", "predict")]
        assert (await client.predict([1])).output == 1
    async with serving(Total(), server_key="k") as client:
        with pytest.raises(ac.AuthenticationError):
            _ = await client.models()


def test_both_clients_have_the_same_methods() -> None:
    def methods(client: type[object]) -> dict[str, list[str]]:
        return {
            name: list(inspect.signature(member).parameters)
            for name, member in inspect.getmembers(client, inspect.isfunction)
            if not name.startswith("_")
        }

    assert methods(Client) == methods(AsyncClient)


def test_regions_send_one_file_and_return_a_result_for_each() -> None:
    requests: list[httpx2.Request] = []
    texts = [{"text": "a", "lines": []}, {"text": "b", "lines": []}]
    with FakeServerClient(recorder(requests, answer(*texts))) as client:
        results = client.infer_regions("ocr", b"photo", [[0, 0, 5, 5], (5, 0, 9, 5)], result_type=ac.OcrResult)
        assert client.infer_regions("ocr", b"photo", []) == []
    assert [result.text for result in results] == ["a", "b"]
    assert len(requests) == 1
    assert requests[0].read().count(b"photo") == 1
    assert b"[[0.0, 0.0, 5.0, 5.0], [5.0, 0.0, 9.0, 5.0]]" in requests[0].read()
