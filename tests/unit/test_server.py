"""The HTTP API, called in process without a network."""

import asyncio
import base64
import io
import json
import re
import threading
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from pathlib import Path
from typing import override

import httpx
import numpy as np
import pytest
from PIL import Image as PilImage
from pydantic import Field
from server_modes import ServeHttp
from structlog.testing import capture_logs

from anybatch import BatchConfig, Engine, Image, Model, Params, batched
from anybatch.server.app import ServerSettings, create_app
from anybatch.server.auth import KeyFile, SharedKey
from anybatch.server.backend import LocalBackend
from anybatch.server.metrics import ServerMetrics

pytestmark = pytest.mark.anyio
SETTINGS = ServerSettings(model_name="toy", access_log_sample=1.0)


class DetectParams(Params):
    conf: float = Field(0.5, ge=0, le=1)
    classes: list[int] | None = None


class Detector(Model[Image, DetectParams]):
    """Finds "red" when the image is redder than ``conf``."""

    task = "detect"

    @batched(max_batch_size=8, max_wait_ms=20)
    def forward(self, images: list[Image]) -> list[np.float32]:
        return [np.float32(image[..., 0].mean() / 255) for image in images]

    @override
    async def run(self, item: Image, params: DetectParams) -> dict[str, object]:
        score = await self.forward(item)
        found = [{"label": "red", "score": score, "box": np.array([0, 0, item.shape[1], item.shape[0]])}]
        return {"detections": found if score >= params.conf else [], "classes": params.classes}


class Echo(Model[str]):
    task = "echo"

    @batched(max_wait_ms=0)
    def forward(self, texts: list[str]) -> list[str]:
        if "crash" in texts:
            raise ValueError("private text")
        return texts


class Blocked(Model[str]):
    task = "echo"

    def __init__(self) -> None:
        self.entered: threading.Event = threading.Event()
        self.gate: threading.Event = threading.Event()
        self.seen: list[str] = []

    @batched(max_batch_size=1, max_wait_ms=0)
    def forward(self, texts: list[str]) -> list[str]:
        self.seen += texts
        self.entered.set()
        assert self.gate.wait(10)
        return texts


type ClientFor = Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]]


@pytest.fixture
def client_for(serve_http: ServeHttp) -> ClientFor:
    def build[InputT, ParamsT: Params](
        model: Model[InputT, ParamsT], settings: ServerSettings = SETTINGS, **options: object
    ) -> AbstractAsyncContextManager[httpx.AsyncClient]:
        metrics = ServerMetrics()
        engine = Engine(model, on_batch=metrics.record_batch, **options)  # pyright: ignore[reportArgumentType]
        return serve_http(LocalBackend(engine, metrics), settings)

    return build


def png(red: int = 255, size: tuple[int, int] = (4, 2)) -> bytes:
    buffer = io.BytesIO()
    PilImage.new("RGB", size, (red, 0, 0)).save(buffer, "PNG")
    return buffer.getvalue()


async def test_json_request_returns_openai_style_list(client_for: ClientFor) -> None:
    images = [base64.b64encode(png(red)).decode() for red in (255, 0)]
    async with client_for(Detector()) as client:
        response = await client.post("/v1/detect", json={"model": "toy", "input": images, "conf": 0.9})
    body = response.json()
    assert response.status_code == 200
    assert body["object"] == "list"
    assert body["model"] == "toy"
    assert body["id"].startswith("detect-")
    assert [entry["index"] for entry in body["data"]] == [0, 1]
    assert body["data"][0]["object"] == "detection"
    assert body["data"][0]["detections"] == [{"label": "red", "score": 1.0, "box": [0, 0, 4, 2]}]
    assert body["data"][1]["detections"] == []
    assert body["usage"] == {"inputs": 2}
    assert body["timings"].keys() == {"decode_ms", "queue_ms", "infer_ms", "total_ms"}


async def test_tokens_are_summed_in_usage(client_for: ClientFor) -> None:
    class Counting(Echo):
        @override
        async def run(self, item: str, params: Params) -> str:
            self.count_tokens(len(item.split()))
            return await self.forward(item)

    async with client_for(Counting()) as client:
        body = (await client.post("/v1/echo", json={"input": ["one two", "three"]})).json()
        metrics = (await client.get("/metrics")).text
    assert body["usage"] == {"inputs": 2, "prompt_tokens": 3, "total_tokens": 3}
    assert "anybatch:prompt_tokens_total 3.0" in metrics


async def test_file_upload_is_equivalent_to_json(client_for: ClientFor) -> None:
    async with client_for(Detector()) as client:
        response = await client.post(
            "/v1/detect",
            files=[("file", ("a.png", png())), ("file", ("b.png", png(0)))],
            data={"conf": "0.9", "classes": "[1, 2]"},
        )
    body = response.json()
    assert response.status_code == 200, body
    assert [len(entry["detections"]) for entry in body["data"]] == [1, 0]
    assert body["data"][0]["classes"] == [1, 2]


async def test_concurrent_requests_share_a_batch(client_for: ClientFor) -> None:
    async with client_for(Detector()) as client:
        responses = await asyncio.gather(
            *(client.post("/v1/detect", files={"file": png()}) for _ in range(8)),
        )
        metrics = (await client.get("/metrics")).text
    assert {response.status_code for response in responses} == {200}
    assert 'anybatch:batch_size_sum{stage="forward"} 8.0' in metrics
    batches = float(metrics.split('anybatch:batch_size_count{stage="forward"} ')[1].split("\n")[0])
    assert batches < 8
    assert 'anybatch:requests_total{status="200"} 8.0' in metrics
    assert "anybatch:inputs_total 8.0" in metrics
    assert "anybatch:decode_seconds_count 8.0" in metrics
    assert "anybatch:requests_running 0.0" in metrics


@pytest.mark.parametrize(
    ("body", "status", "message"),
    [
        ({"input": "a", "model": "other"}, 404, "'other' is not served"),
        ({"inputs": "a"}, 400, '"input" field'),
        ({"input": []}, 400, "no input"),
        ({"input": "a", "cnof": 1}, 400, "cnof"),
        ({"input": ["a", 5]}, 400, r"input[1]: Input should be a valid string"),
        ({"input": "a", "model": 5}, 400, "model must be a string"),
        ([1], 400, '"input" field'),
    ],
)
async def test_wrong_request_gets_a_clear_error(client_for: ClientFor, body: object, status: int, message: str) -> None:
    async with client_for(Echo()) as client:
        response = await client.post("/v1/echo", json=body)
    error = response.json()["error"]
    assert response.status_code == error["code"] == status
    assert error["type"] == "invalid_request_error"
    assert message in error["message"]


async def test_malformed_bodies_and_paths_use_the_same_error_shape(client_for: ClientFor) -> None:
    async with client_for(Echo()) as client:
        responses = [
            await client.post("/v1/echo", content=b"{", headers={"content-type": "application/json"}),
            await client.post("/v1/echo", files={"image": b"x"}),
            await client.post("/v1/echo", content=b"x", headers={"content-type": "multipart/form-data"}),
            await client.post("/v1/detect", json={}),
            await client.get("/v1/echo"),
        ]
    assert [response.status_code for response in responses] == [400, 400, 400, 404, 405]
    assert all(response.json()["error"]["message"] for response in responses)


async def test_large_body_is_rejected(client_for: ClientFor) -> None:
    async with client_for(Echo(), replace(SETTINGS, max_body_bytes=100)) as client:
        as_json = await client.post("/v1/echo", json={"input": "a" * 200})
        as_file = await client.post("/v1/echo", files={"file": b"a" * 200})
    for response in (as_json, as_file):
        assert response.status_code == 413
        assert response.json()["error"]["type"] == "invalid_request_error"


async def test_model_failure_hides_details_and_spares_others(client_for: ClientFor) -> None:
    with capture_logs() as logs:
        async with client_for(Echo(), batch_configs={"forward": BatchConfig(8, 20)}) as client:
            crashed, fine = await asyncio.gather(
                client.post("/v1/echo", json={"input": "crash"}), client.post("/v1/echo", json={"input": "ok"})
            )
    assert fine.json()["data"][0]["output"] == "ok"
    assert crashed.status_code == 500
    assert "private" not in crashed.text
    (failure,) = [entry for entry in logs if entry["event"] == "request_failed"]
    assert failure["log_level"] == "error"
    assert failure["request_id"] in crashed.json()["error"]["message"]


async def test_api_key_protects_v1_only(client_for: ClientFor) -> None:
    async with client_for(Echo(), replace(SETTINGS, authenticator=SharedKey("key"))) as client:
        assert (await client.post("/v1/echo", json={"input": "a"})).status_code == 401
        assert (await client.get("/v1/models", headers={"authorization": "Bearer wrong"})).status_code == 401
        headers = {"authorization": "Bearer key"}
        assert (await client.post("/v1/echo", json={"input": "a"}, headers=headers)).status_code == 200
        models = (await client.get("/v1/models", headers=headers)).json()
        assert models["data"][0]["id"] == "toy"
        assert (await client.get("/health")).json() == {"status": "ok"}
        assert (await client.get("/metrics")).status_code == 200


async def test_log_names_the_client_but_never_the_key(client_for: ClientFor, tmp_path: Path) -> None:
    path = tmp_path / "clients.keys"
    _ = path.write_text("mobile-app: secret-1\nbilling: secret-2\n")
    with capture_logs() as logs:
        async with client_for(Echo(), replace(SETTINGS, authenticator=KeyFile(path))) as client:
            for key in ("secret-1", "secret-2", "secret-3"):
                _ = await client.post("/v1/echo", json={"input": "a"}, headers={"authorization": f"Bearer {key}"})
    finished = [entry for entry in logs if entry["event"] == "request_finished"]
    assert [(entry["status"], entry.get("client")) for entry in finished] == [
        (200, "mobile-app"),
        (200, "billing"),
        (401, None),
    ]
    assert "secret" not in str(logs)


async def test_documentation_asks_for_a_key_only_when_one_is_required(client_for: ClientFor) -> None:
    async with client_for(Echo(), replace(SETTINGS, authenticator=SharedKey("key"))) as client:
        protected = (await client.get("/openapi.json")).json()
    async with client_for(Echo()) as client:
        public = (await client.get("/openapi.json")).json()
    assert protected["components"]["securitySchemes"]["api_key"] == {"type": "http", "scheme": "bearer"}
    assert protected["paths"]["/v1/echo"]["post"]["security"] == [{"api_key": []}]
    assert protected["paths"]["/v1/models"]["get"]["security"] == [{"api_key": []}]
    assert "security" not in protected["paths"]["/health"]["get"]
    assert "securitySchemes" not in public["components"]


async def test_full_queue_answers_429_and_slow_model_504(client_for: ClientFor) -> None:
    model = Blocked()
    async with client_for(model, max_pending=1, timeout_seconds=0.2) as client:
        slow = asyncio.create_task(client.post("/v1/echo", json={"input": "a"}))
        assert await asyncio.to_thread(model.entered.wait, 10)
        rejected = await client.post("/v1/echo", json={"input": "b"})
        metrics = (await client.get("/metrics")).text
        timed_out = await slow
        model.gate.set()
    assert rejected.status_code == 429
    assert rejected.headers["retry-after"] == "1"
    assert rejected.json()["error"]["type"] == "rate_limit_error"
    assert "anybatch:requests_running 1.0" in metrics
    assert timed_out.status_code == 504


async def test_disconnected_client_does_not_reach_the_model() -> None:
    model = Blocked()
    metrics = ServerMetrics()
    engine = Engine(model)
    app = create_app(engine, SETTINGS, metrics)
    disconnect = asyncio.Event()
    sent: list[object] = []
    messages = [{"type": "http.request", "body": b'{"input": "gone"}', "more_body": False}]

    async def receive() -> dict[str, object]:
        if messages:
            return messages.pop()
        _ = await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: object) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/v1/echo", "raw_path": b"/v1/echo", "query_string": b"",
             "headers": [(b"content-type", b"application/json")], "http_version": "1.1", "scheme": "http",
             "root_path": "", "server": ("test", 80), "client": ("test", 1), "asgi": {"version": "3.0"}}  # fmt: skip
    async with app.router.lifespan_context(app):
        first = asyncio.create_task(engine.infer("first"))
        assert await asyncio.to_thread(model.entered.wait, 10)
        call = asyncio.create_task(app(scope, receive, send))
        while engine.waiting_requests == 0:
            await asyncio.sleep(0)
        disconnect.set()
        await call
        assert engine.pending == 1
        model.gate.set()
        _ = await first
    assert model.seen == ["first"]
    assert 'anybatch:requests_total{status="499"} 1.0' in metrics.render().decode()


async def test_client_that_leaves_during_the_upload_is_not_a_model_failure() -> None:
    metrics = ServerMetrics()
    app = create_app(Engine(Echo()), SETTINGS, metrics)
    messages = [
        {"type": "http.request", "body": b'{"input": ', "more_body": True},
        {"type": "http.disconnect"},
    ]

    async def receive() -> dict[str, object]:
        return messages.pop(0)

    async def send(message: object) -> None:
        pass

    scope = {"type": "http", "method": "POST", "path": "/v1/echo", "query_string": b"",
             "headers": [(b"content-type", b"application/json")]}  # fmt: skip
    with capture_logs() as logs:
        async with app.router.lifespan_context(app):
            await app(scope, receive, send)
    assert 'anybatch:requests_total{status="499"} 1.0' in metrics.render().decode()
    assert not [entry for entry in logs if entry["event"] == "request_failed"]


async def test_only_a_sample_of_routine_requests_is_logged(client_for: ClientFor) -> None:
    quiet = replace(SETTINGS, access_log_sample=0.0)
    with capture_logs() as logs:
        async with client_for(Echo(), quiet) as client:
            _ = await client.post("/v1/echo", json={"input": "a"})
            _ = await client.post("/v1/echo", json={"input": 5})
        async with client_for(Echo(), replace(quiet, slow_request_seconds=0.0)) as client:
            _ = await client.post("/v1/echo", json={"input": "a"})
    statuses = [entry["status"] for entry in logs if entry["event"] == "request_finished"]
    assert statuses == [400, 200]


async def test_documentation_shows_the_parameters_of_the_model(client_for: ClientFor) -> None:
    async with client_for(Detector()) as client:
        schema = (await client.get("/openapi.json")).json()
    content = schema["paths"]["/v1/detect"]["post"]["requestBody"]["content"]
    body = content["application/json"]["schema"]
    assert set(body["properties"]) == {"model", "input", "conf", "classes", "regions"}
    assert body["properties"]["conf"]["maximum"] == 1
    assert body["required"] == ["input"]
    assert "file" in content["multipart/form-data"]["schema"]["properties"]


async def test_playground_is_served_without_a_key_and_loads_only_its_own_files(client_for: ClientFor) -> None:
    settings = replace(SETTINGS, authenticator=SharedKey("key"))
    async with client_for(Echo(), settings) as client:
        page = await client.get("/playground")
        links = re.findall(r'(?:src|href)="(playground/[^"]+)"', page.text)
        files = [await client.get(f"/{link}") for link in links]
        imports = re.findall(r'^import .* from "\./(.+)";$', files[-1].text, re.MULTILINE)
        modules = [await client.get(f"/playground/{name}") for name in imports]
        schema = (await client.get("/openapi.json")).json()
    assert len(modules) == 3
    assert {module.headers["content-type"].partition(";")[0] for module in modules} == {"text/javascript"}
    assert page.headers["content-type"].startswith("text/html")
    assert "default-src 'none'" in page.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in page.headers["content-security-policy"]
    assert [file.status_code for file in files] == [200, 200]
    assert [file.headers["content-type"].partition(";")[0] for file in files] == ["text/css", "text/javascript"]
    assert not [path for path in schema["paths"] if "playground" in path]


async def test_playground_can_be_turned_off(client_for: ClientFor) -> None:
    async with client_for(Echo(), replace(SETTINGS, playground=False)) as client:
        responses = [await client.get(path) for path in ("/playground", "/playground/app.js")]
    assert [response.status_code for response in responses] == [404, 404]


async def test_docs_are_turned_off_together_with_the_playground(client_for: ClientFor) -> None:
    paths = ("/docs", "/redoc", "/openapi.json", "/playground", "/playground/app.js", "/playground/examples")
    async with client_for(Echo(), SETTINGS) as client:
        served = [(await client.get(path)).status_code for path in paths]
    async with client_for(Echo(), replace(SETTINGS, docs=False)) as client:
        hidden = [(await client.get(path)).status_code for path in paths]
        answer = await client.post("/v1/echo", json={"input": "a"})
        health = await client.get("/health")
    assert served == [200] * len(paths)
    assert hidden == [404] * len(paths)
    assert answer.status_code == health.status_code == 200


def test_reserved_parameter_name_is_rejected() -> None:
    class Bad(Params):
        input: int = 1

    class BadModel(Model[str, Bad]):
        task = "echo"

        @batched()
        def forward(self, texts: list[str]) -> list[str]:
            return texts

    with pytest.raises(TypeError, match=r"reserved by the API: \['input'\]"):
        _ = create_app(Engine(BadModel()), SETTINGS, ServerMetrics())


async def test_large_file_stays_in_memory(client_for: ClientFor, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object, **__: object) -> None:
        raise AssertionError("A temporary file was created.")

    monkeypatch.setattr("tempfile.TemporaryFile", fail)
    noise = np.random.default_rng(0).integers(0, 256, (800, 800, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    PilImage.fromarray(noise).save(buffer, "PNG")
    assert len(buffer.getvalue()) > 1024 * 1024
    async with client_for(Detector()) as client:
        response = await client.post("/v1/detect", files={"file": buffer.getvalue()}, data={"conf": "0"})
    assert response.status_code == 200, response.text
    assert response.json()["data"][0]["detections"][0]["box"] == [0, 0, 800, 800]


async def test_deeply_nested_form_field_is_a_client_error(client_for: ClientFor) -> None:
    async with client_for(Detector()) as client, asyncio.timeout(10):
        # The first depth used to stall an API server, the second one gave 500.
        for depth in (5_000, 200_000):
            data = {"classes": "[" * depth + "]" * depth}
            response = await client.post("/v1/detect", files={"file": png()}, data=data)
            assert response.status_code == 400, response.text


async def test_media_type_of_a_form_may_have_capitals(client_for: ClientFor) -> None:
    async with client_for(Detector()) as client:
        request = client.build_request("POST", "/v1/detect", files={"file": png()})
        request.headers["content-type"] = request.headers["content-type"].replace("multipart", "Multipart")
        response = await client.send(request)
    assert response.status_code == 200, response.text


class Shapes(Model[Image, DetectParams]):
    """Returns the shape and the sum of what it gets, and writes over it."""

    task = "shapes"

    @batched(max_batch_size=8, max_wait_ms=20)
    def forward(self, images: list[Image]) -> list[list[int]]:
        answers = [[*image.shape[:2], int(image.sum())] for image in images]
        for image in images:
            image[:] = 0
        return answers


PIXELS = np.arange(20 * 30 * 3).astype(np.uint8).reshape(20, 30, 3)


def photo_file() -> bytes:
    file = io.BytesIO()
    PilImage.fromarray(PIXELS).save(file, "PNG")
    return file.getvalue()


@pytest.mark.parametrize("as_form", [True, False])
async def test_regions_are_handled_as_images_of_their_own(client_for: ClientFor, as_form: bool) -> None:
    regions = [[0, 0, 10, 20], [5.5, 2, 100, 19.1], [0, 0, 10, 20]]
    async with client_for(Shapes(), SETTINGS) as client:
        if as_form:
            fields = {"regions": json.dumps(regions)}
            response = await client.post("/v1/shapes", files={"file": photo_file()}, data=fields)
        else:
            body = {"input": base64.b64encode(photo_file()).decode(), "regions": regions}
            response = await client.post("/v1/shapes", json=body)
    first, second = PIXELS[:, :10], PIXELS[2:20, 5:]
    expected = [[20, 10, int(first.sum())], [18, 25, int(second.sum())], [20, 10, int(first.sum())]]
    assert [entry["output"] for entry in response.json()["data"]] == expected
    assert [entry["index"] for entry in response.json()["data"]] == [0, 1, 2]
    assert response.json()["usage"] == {"inputs": 3}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"regions": []}, "at least one box"),
        ({"regions": [1, 2, 3, 4]}, r"must be a list of \[x1, y1, x2, y2\]"),
        ({"regions": [[1, 2, 3]]}, r"must be a list of \[x1, y1, x2, y2\]"),
        ({"regions": [[0, 0, 5, 5], [9, 0, 5, 5]]}, r"regions\[1\]: A box must be"),
        ({"regions": [[0, 0, 5, 5], [30, 0, 40, 5]]}, r"regions\[1\]: The box lies outside"),
        ({"regions": [[0, 0, 5, 5]], "input": ["a", "b"]}, "exactly one image"),
        ({"regions": [[0, 0, 5, 5]], "background": True}, "background job cannot have regions"),
        ({"regions": [[0, 0, 5, 5]] * 300}, "at most 256 inputs, got 300"),
    ],
)
async def test_wrong_regions_are_explained(client_for: ClientFor, change: dict[str, object], message: str) -> None:
    async with client_for(Shapes(), SETTINGS) as client:
        body = {"input": base64.b64encode(photo_file()).decode(), **change}
        response = await client.post("/v1/shapes", json=body)
    assert response.status_code == 400
    assert re.search(message, response.json()["error"]["message"])


async def test_models_without_images_know_no_regions(client_for: ClientFor) -> None:
    async with client_for(Echo(), SETTINGS) as client:
        response = await client.post("/v1/echo", json={"input": "a", "regions": [[0, 0, 5, 5]]})
        schema = (await client.get("/openapi.json")).text
    assert response.status_code == 400
    assert "regions" in response.json()["error"]["message"]
    assert "regions" not in schema


async def test_regions_are_documented(client_for: ClientFor) -> None:
    async with client_for(Shapes(), SETTINGS) as client:
        body = (await client.get("/openapi.json")).json()["paths"]["/v1/shapes"]["post"]["requestBody"]
    assert "regions" in body["content"]["multipart/form-data"]["schema"]["properties"]
