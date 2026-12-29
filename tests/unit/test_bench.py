"""The benchmark against a real server in another process."""

import asyncio
import contextlib
import json
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from anybatch.bench import BenchError, LevelResult, Payload, file_payload, find_endpoint, json_payload, run_level
from anybatch.cli import app

EXAMPLE = Path(__file__).parents[2] / "examples" / "one_stage.py"


@pytest.fixture(scope="module")
def server() -> Generator[str, None, None]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "anybatch.cli", "serve", str(EXAMPLE), "--port", str(port), "--api-key", "key"]
    with subprocess.Popen(command, stdout=subprocess.DEVNULL) as process:
        deadline = time.monotonic() + 20
        while True:
            try:
                _ = asyncio.run(find_endpoint(url, "key"))
                break
            except BenchError:
                assert time.monotonic() < deadline
                time.sleep(0.05)
        yield url
        process.terminate()


def test_level_reports_clients_and_server(server: str) -> None:
    payloads = [json_payload("a great day", {})]
    result = asyncio.run(
        run_level(server, "/v1/classify", payloads, concurrency=8, seconds=0.5, warmup_seconds=0.1, api_key="key")
    )
    assert result.requests > 8
    # They differ by the requests at both ends, at most one for each client.
    assert result.requests_per_second == pytest.approx(result.requests / 0.5, abs=8 / 0.5)
    assert 0 < result.p50_ms <= result.p95_ms <= result.p99_ms
    assert result.errors == {}
    assert 1 < result.stages["forward"].mean_batch <= 8
    assert 0 < result.stages["forward"].busy <= 1
    if sys.platform == "linux":
        assert result.server_cpu_cores is not None
        assert result.server_cpu_cores > 0


def test_slow_model_with_many_clients_is_measured_at_full_speed() -> None:
    """A batch of 4 takes 0.3 s, so 8 clients wait 0.6 s: longer than the warm-up and the measurement."""

    async def measure() -> LevelResult:
        queue: asyncio.Queue[asyncio.Future[None]] = asyncio.Queue()

        async def model() -> None:
            while True:
                batch = [await queue.get() for _ in range(4)]
                await asyncio.sleep(0.3)
                for answer in batch:
                    answer.set_result(None)

        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            with contextlib.suppress(asyncio.IncompleteReadError):
                while head := await reader.readuntil(b"\r\n\r\n"):
                    if head.startswith(b"POST"):
                        answer = asyncio.get_running_loop().create_future()
                        queue.put_nowait(answer)
                        await answer
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            writer.close()

        running = asyncio.create_task(model())
        async with await asyncio.start_server(handle, "127.0.0.1", 0) as slow_server:
            port = slow_server.sockets[0].getsockname()[1]
            result = await run_level(
                f"http://127.0.0.1:{port}", "/", [Payload("", b"")], concurrency=8, seconds=0.5, warmup_seconds=0.1
            )
        _ = running.cancel()
        return result

    result = asyncio.run(measure())
    assert result.requests_per_second == pytest.approx(4 / 0.3, rel=0.15)
    assert result.p50_ms == pytest.approx(600, rel=0.15)


def test_command_prints_a_table_and_writes_json(server: str, tmp_path: Path) -> None:
    text = tmp_path / "input.txt"
    _ = text.write_text("good")
    output = tmp_path / "result.json"
    arguments = ["bench", str(text), "--url", server, "--api-key", "key", "--concurrency", "1,2", "--seconds", "0.2"]
    result = CliRunner().invoke(app, [*arguments, "--output", str(output)])
    assert result.exit_code == 0, result.output
    assert "Sentiment" in result.output
    saved = json.loads(output.read_text())
    assert [level["concurrency"] for level in saved["levels"]] == [1, 2]


def test_rejected_requests_show_the_answer_of_the_server(server: str) -> None:
    payloads = [json_payload("a", {"cnof": "1"})]
    with pytest.raises(BenchError, match="cnof"):
        _ = asyncio.run(
            run_level(server, "/v1/classify", payloads, concurrency=1, seconds=0.2, warmup_seconds=0, api_key="key")
        )


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--url", "http://127.0.0.1:1", "--input", "a"], "No answer from http://127.0.0.1:1"),
        (["--url", "localhost:8000", "--input", "a"], "must look like http://host:port"),
        ([], "Nothing to send"),
        (["--input", "a", "--param", "conf"], "expected name=value"),
        (["--input", "a", "--concurrency", "0"], "must be positive"),
    ],
)
def test_wrong_arguments_are_explained(arguments: list[str], message: str) -> None:
    result = CliRunner().invoke(app, ["bench", *arguments])
    assert result.exit_code == 1
    assert message in result.output


def test_wrong_key_is_reported(server: str) -> None:
    with pytest.raises(BenchError, match="401"):
        _ = asyncio.run(find_endpoint(server, "wrong"))


def test_file_payload_carries_params_and_content(tmp_path: Path) -> None:
    path = tmp_path / "a.bin"
    _ = path.write_bytes(b"\x00\r\n\xff")
    payload = file_payload(path, {"conf": "0.4"})
    assert b'name="conf"\r\n\r\n0.4\r\n' in payload.body
    assert b"\r\n\r\n\x00\r\n\xff\r\n--" in payload.body
