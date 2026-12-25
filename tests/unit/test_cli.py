"""The real command in a real process: startup, a request, logs, shutdown."""

import inspect
import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

from anybatch.cli import serve
from anybatch.config import ServerConfig

EXAMPLE = Path(__file__).parents[2] / "examples" / "two_stages.py"
COMMAND = [sys.executable, "-m", "anybatch.cli", "serve", str(EXAMPLE)]


def test_serve_answers_logs_json_and_stops_cleanly() -> None:
    arguments = [
        "--port",
        "0",
        "--log-format",
        "json",
        "--access-log-sample",
        "1",
        "--max-batch-size",
        "recognize=2",
        "--log-level",
        "debug",
    ]
    with subprocess.Popen([*COMMAND, *arguments], stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        lines: list[str] = []
        try:
            for line in process.stdout:
                lines.append(line)
                if found := re.search(r"http://127\.0\.0\.1:(\d+)", line):
                    break
            else:
                pytest.fail(f"The server did not start: {lines}")
            response = httpx.post(f"http://127.0.0.1:{found[1]}/v1/ocr", json={"input": "a/b/c", "min_length": 1})
            process.send_signal(signal.SIGTERM)
            deadline = time.monotonic() + 10
            lines += process.stdout.readlines()
            _ = process.wait(max(0.1, deadline - time.monotonic()))
        finally:
            process.kill()
    assert response.json()["data"][0]["lines"] == ["A", "B", "C"]
    events = [json.loads(line) for line in lines]
    assert all({"ts", "level", "event"} <= event.keys() for event in events)
    by_name = {event["event"]: event for event in events}
    assert by_name["request_finished"]["status"] == 200
    assert by_name["request_finished"]["request_id"] == response.json()["id"]
    assert by_name["engine_stopped"]["drained"] is True
    sizes = [event["batch_size"] for event in events if event.get("stage") == "recognize"]
    assert sizes == [2, 1]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--weights", "a.pt"], "Unknown option --weights"),
        (["--max-batch-size", "read=2"], "the model has stages detect, recognize"),
        (["--max-wait-ms", "soon"], "expected a number"),
        (["--max-batch-size", "0"], "max_batch_size must be at least 1"),
        (["--api-key", "a", "--api-keys-file", "clients.keys"], "exclude each other"),
        (["--api-key", ""], "is empty"),
        (["--api-keys-file", "missing.keys"], "missing.keys"),
        (["--jobs-dir", str(EXAMPLE)], "two_stages.py"),
        (["--jobs-rpm", "0"], "--jobs-rpm"),
        (["--engine", "thread", "--api-server-count", "2"], "needs engine: process"),
    ],
)
def test_wrong_arguments_end_with_a_short_message(arguments: list[str], message: str) -> None:
    result = subprocess.run([*COMMAND, *arguments], capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 2
    # Typer forces colors on GitHub Actions, and they split the name of an option.
    stderr = re.sub(r"\x1b\[[\d;]*m", "", result.stderr)
    assert message in stderr
    assert "Traceback" not in stderr


def test_help_shows_the_defaults_that_apply() -> None:
    defaults = {name: field.default for name, field in ServerConfig.model_fields.items()}
    parameters = inspect.signature(serve).parameters
    assert {name: parameters[name].default for name in defaults} == defaults


def test_model_must_be_named() -> None:
    result = subprocess.run([*COMMAND[:-1], "--port", "0"], capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 2
    assert "ANYBATCH_MODEL" in result.stderr
