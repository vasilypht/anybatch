"""``--engine process`` and ``--api-server-count`` with real processes: start, stop, and failures."""

import json
import os
import re
import signal
import socket
import subprocess
import sys
from collections.abc import Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs file descriptors that children inherit")

SCRIPT = """
import time
import anybatch as ab

class Sleeper(ab.Model):
    task = "predict"

    @ab.batched(max_batch_size=8, max_wait_ms=0)
    def forward(self, seconds: list[float]) -> list[float]:
        time.sleep(max(seconds))
        return seconds

if __name__ == "__main__":
    ab.serve(Sleeper(), port=0, api_server_count=2, access_log_sample=1.0, log_format="json")
"""


class Server:
    """A running server and the log it has written so far."""

    def __init__(self, process: subprocess.Popen[str]) -> None:
        assert process.stdout is not None
        self.process: subprocess.Popen[str] = process
        self._lines: Iterator[str] = iter(process.stdout)
        self.events: list[dict[str, object]] = []
        self.url: str = str(self.wait_for("server_started")["url"])

    @property
    def children(self) -> list[int]:
        started = (re.search(r"Started server process \[(\d+)\]", str(event["event"])) for event in self.events)
        return [int(match[1]) for match in started if match]

    def wait_for(self, name: str) -> dict[str, object]:
        for line in self._lines:
            self.events.append(json.loads(line))
            if self.events[-1]["event"] == name:
                return self.events[-1]
        pytest.fail(f"The server ended without {name}: {self.events}")

    def finish(self) -> int:
        """Read the rest of the log, which ends when the last process does."""
        self.events += [json.loads(line) for line in self._lines]
        return self.process.wait(10)


@pytest.fixture
def server(tmp_path: Path) -> Generator[Server, None, None]:
    script = tmp_path / "sleeper.py"
    _ = script.write_text(SCRIPT)
    with run(str(script)) as process:
        yield Server(process)


@contextmanager
def run(*arguments: str) -> Generator[subprocess.Popen[str], None, None]:
    with subprocess.Popen([sys.executable, *arguments], stdout=subprocess.PIPE, text=True) as process:
        try:
            yield process
        finally:
            process.kill()


def predict(url: str, seconds: float) -> httpx.Response:
    return httpx.post(f"{url}/v1/predict", json={"input": seconds}, timeout=10)


def test_processes_share_the_model_and_finish_requests_before_they_stop(server: Server) -> None:
    assert len(set(server.children)) == 2
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda _: predict(server.url, 0.01), range(24)))
        metrics = httpx.get(f"{server.url}/metrics").text
        running = [pool.submit(predict, server.url, 0.5) for _ in range(4)]
        while "anybatch:requests_running 0.0" in httpx.get(f"{server.url}/metrics").text:
            pass
        server.process.send_signal(signal.SIGTERM)
        answers += [future.result() for future in running]
    assert {answer.status_code for answer in answers} == {200}
    assert 'anybatch:requests_total{status="200"} 24.0' in metrics
    assert 'anybatch:queue_seconds_count{stage="forward"} 24.0' in metrics
    assert server.finish() == 0
    assert server.events[-1]["event"] == "engine_stopped"
    assert server.events[-1]["drained"] is True


def test_engine_can_have_its_own_process_with_one_api_server(tmp_path: Path) -> None:
    script = tmp_path / "sleeper.py"
    _ = script.write_text(SCRIPT.replace("api_server_count=2", 'engine="process"'))
    with run(str(script)) as process:
        server = Server(process)
        answer = predict(server.url, 0.0)
        process.send_signal(signal.SIGINT)
        assert server.finish() == 0
    assert answer.status_code == 200
    assert len(server.children) == 1
    assert server.children != [process.pid]


def test_end_of_an_api_server_stops_the_whole_server(server: Server) -> None:
    os.kill(server.children[0], signal.SIGKILL)
    assert server.finish() == 1
    names = [event["event"] for event in server.events]
    assert "api_server_exited" in names
    assert "engine_stopped" in names


def test_api_servers_do_not_outlive_the_engine(server: Server) -> None:
    server.process.kill()
    _ = server.finish()
    assert [event["event"] for event in server.events].count("engine_lost") == 2


def test_taken_port_is_reported_before_the_model_loads(tmp_path: Path) -> None:
    script = tmp_path / "sleeper.py"
    _ = script.write_text(SCRIPT)
    with socket.create_server(("127.0.0.1", 0)) as other:
        port = other.getsockname()[1]
        arguments = ["-m", "anybatch.cli", "serve", str(script), "--port", str(port), "--api-server-count", "2"]
        arguments += ["--log-format", "json"]
        with run(*arguments) as process:
            output, _ = process.communicate(timeout=30)
    assert process.returncode == 1
    (event,) = [json.loads(line) for line in output.splitlines()]
    assert event["event"] == "port_not_available"
    assert event["port"] == port
