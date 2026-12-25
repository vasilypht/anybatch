"""Serving a model from Python: ``ab.create_app`` and ``ab.serve``."""

import re
import signal
import subprocess
import sys
from pathlib import Path
from typing import override

import anyio
import httpx
import pytest
import structlog
from fastapi import FastAPI

import anybatch as ab
from anybatch.config import ConfigError

pytestmark = pytest.mark.anyio


class Upper(ab.Model):
    task = "echo"

    def __init__(self) -> None:
        self.is_loaded: bool = False

    @override
    def load(self) -> None:
        self.is_loaded = True

    @ab.batched(max_wait_ms=0)
    def forward(self, texts: list[str]) -> list[str]:
        if "crash" in texts:
            secret = "private text"
            raise ValueError(secret)
        return [text.upper() for text in texts]


def client_of(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test")


async def test_app_loads_the_model_on_start_and_accepts_own_routes() -> None:
    model = Upper()
    app = ab.create_app(model)

    @app.get("/version")
    async def version() -> str:
        return "7"

    assert not model.is_loaded
    async with app.router.lifespan_context(app), client_of(app) as client:
        answer = (await client.post("/v1/echo", json={"input": "a"})).json()
        assert (await client.get("/version")).json() == "7"
    assert model.is_loaded
    assert answer["model"] == "Upper"
    assert answer["data"][0]["output"] == "A"


async def test_app_mounted_in_another_application_keeps_its_api() -> None:
    inner = ab.create_app(Upper(), served_model_name="upper", api_key="k", max_body_mb=1)
    outer = FastAPI(lifespan=inner.router.lifespan_context)
    outer.mount("/ml", inner)
    headers = {"Authorization": "Bearer k"}
    async with outer.router.lifespan_context(outer), client_of(outer) as client:
        answer = await client.post("/ml/v1/echo", json={"input": "a"}, headers=headers)
        too_large = await client.post("/ml/v1/echo", json={"input": "a" * 1024**2}, headers=headers)
        no_key = await client.post("/ml/v1/echo", json={"input": "a"})
        schema = (await client.get("/ml/openapi.json")).json()
        page = await client.get("/ml/playground")
        files = [
            await client.get(f"/ml/{link}") for link in re.findall(r'(?:src|href)="(playground/[^"]+)"', page.text)
        ]
    assert answer.json()["data"][0]["output"] == "A"
    assert too_large.status_code == 413
    assert no_key.status_code == 401
    assert schema["servers"] == [{"url": "/ml"}]
    assert files
    assert {response.status_code for response in [page, *files]} == {200}


async def test_mounted_app_runs_background_jobs(tmp_path: Path) -> None:
    inner = ab.create_app(Upper(), jobs_dir=tmp_path / "jobs")
    outer = FastAPI(lifespan=inner.router.lifespan_context)
    outer.mount("/ml", inner)
    async with outer.router.lifespan_context(outer), client_of(outer) as client:
        accepted = await client.post("/ml/v1/echo", json={"input": "a", "background": True})
        assert accepted.status_code == 202
        with anyio.fail_after(10):
            while (job := (await client.get(f"/ml/v1/jobs/{accepted.json()['id']}")).json())["status"] != "completed":
                await anyio.sleep(0.01)
    assert job["data"][0]["output"] == "A"


async def test_failed_job_is_logged_without_inputs_when_logging_is_not_configured(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    structlog.reset_defaults()
    app = ab.create_app(Upper(), jobs_dir=tmp_path / "jobs")
    async with app.router.lifespan_context(app), client_of(app) as client:
        accepted = await client.post("/v1/echo", json={"input": "crash", "background": True})
        path = f"/v1/jobs/{accepted.json()['id']}"
        with anyio.fail_after(10):
            while (await client.get(path)).json()["status"] in ("queued", "in_progress"):
                await anyio.sleep(0.01)
    output = capsys.readouterr().out
    assert "job_input_failed" in output
    assert "ValueError" in output
    assert "private text" not in output


async def test_playground_can_be_turned_off() -> None:
    app = ab.create_app(Upper(), playground=False)
    async with app.router.lifespan_context(app), client_of(app) as client:
        assert (await client.get("/playground")).status_code == 404


async def test_docs_can_be_turned_off_by_a_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANYBATCH_DOCS", "false")
    app = ab.create_app(Upper(), playground=True)
    async with app.router.lifespan_context(app), client_of(app) as client:
        responses = [await client.get(path) for path in ("/docs", "/openapi.json", "/playground")]
    assert [response.status_code for response in responses] == [404, 404, 404]


async def test_playground_offers_the_files_of_a_directory_and_no_others(tmp_path: Path) -> None:
    examples = tmp_path / "examples"
    (examples / "nested").mkdir(parents=True)
    _ = (tmp_path / "secret.txt").write_text("secret")
    _ = (examples / ".hidden").write_text("hidden")
    _ = (examples / "short text.txt").write_text("hello")
    _ = (examples / "page.html").write_text("<script>alert(1)</script>")
    app = ab.create_app(Upper(), api_key="key", playground_examples=examples)
    async with app.router.lifespan_context(app), client_of(app) as client:
        names = (await client.get("/playground/examples")).json()["data"]
        text = await client.get("/playground/examples/short%20text.txt")
        page = await client.get("/playground/examples/page.html")
        others = [
            await client.get(f"/playground/examples/{name}")
            for name in (".hidden", "nested", "..%2Fsecret.txt", "%2E%2E/secret.txt")
        ]
    assert names == ["page.html", "short text.txt"]
    assert text.text == "hello"
    assert page.headers["content-disposition"].startswith("attachment")
    assert "default-src 'none'" in page.headers["content-security-policy"]
    assert {response.status_code for response in others} == {404}


def test_wrong_directory_of_examples_stops_the_start(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not a readable directory"):
        _ = ab.create_app(Upper(), playground_examples=tmp_path / "missing")
    for number in range(51):
        (tmp_path / f"{number}.txt").touch()
    with pytest.raises(ConfigError, match="has 51 files"):
        _ = ab.create_app(Upper(), playground_examples=tmp_path)


async def test_mounted_app_without_its_lifespan_answers_503() -> None:
    outer = FastAPI()
    outer.mount("/ml", ab.create_app(Upper()))
    async with outer.router.lifespan_context(outer), client_of(outer) as client:
        response = await client.post("/ml/v1/echo", json={"input": "a"})
    assert response.status_code == 503
    assert "not started" in response.json()["error"]["message"]


async def test_failure_is_logged_without_inputs_when_logging_is_not_configured(
    capsys: pytest.CaptureFixture[str],
) -> None:
    structlog.reset_defaults()
    app = ab.create_app(Upper())
    async with app.router.lifespan_context(app), client_of(app) as client:
        response = await client.post("/v1/echo", json={"input": "crash"})
    output = capsys.readouterr().out
    assert response.status_code == 500
    assert "request_failed" in output
    assert "ValueError" in output
    assert "private text" not in output
    assert "crash" not in output


async def test_batch_configs_replace_the_limits_of_the_model() -> None:
    app = ab.create_app(Upper(), max_batch_size={"forward": 1})
    async with app.router.lifespan_context(app), client_of(app) as client:
        _ = await client.post("/v1/echo", json={"input": ["a", "b", "c"]})
        metrics = (await client.get("/metrics")).text
    assert 'anybatch:batch_size_count{stage="forward"} 3.0' in metrics


def test_wrong_arguments_are_explained(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="does not take port"):
        _ = ab.create_app(Upper(), port=9000)  # pyright: ignore[reportCallIssue]
    with pytest.raises(ValueError, match="exclude each other"):
        _ = ab.create_app(Upper(), api_key="k", api_keys_file=tmp_path / "clients.keys")
    with pytest.raises(ValueError, match="is empty"):
        _ = ab.create_app(Upper(), api_key="")


def test_import_does_not_load_a_web_framework() -> None:
    code = "import sys, anybatch; print({'fastapi', 'uvicorn', 'torch'} & sys.modules.keys())"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30, check=True)
    assert result.stdout.strip() == "set()"


def test_serve_runs_until_the_process_is_stopped(tmp_path: Path) -> None:
    script = tmp_path / "my_model.py"
    _ = script.write_text(
        """
import anybatch as ab

class Doubler(ab.Model):
    task = "predict"

    @ab.batched()
    def forward(self, batch: list[int]) -> list[int]:
        return [2 * item for item in batch]

if __name__ == "__main__":
    ab.serve(Doubler(), port=0, served_model_name="doubler")
"""
    )
    with subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                if found := re.search(r"http://127\.0\.0\.1:(\d+)", line):
                    break
            else:
                pytest.fail("The server did not start.")
            response = httpx.post(f"http://127.0.0.1:{found[1]}/v1/predict", json={"input": 21})
            process.send_signal(signal.SIGTERM)
            rest = process.stdout.read()
        finally:
            process.kill()
    assert response.json()["model"] == "doubler"
    assert response.json()["data"][0]["output"] == 42
    assert '"event": "engine_stopped"' in rest
