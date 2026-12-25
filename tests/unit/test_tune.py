"""``anybatch tune``: the search on made-up speeds, and one real run."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from anybatch.bench import BenchError, LevelResult, StageLoad
from anybatch.tune import Trial, Variant, tune

EXAMPLE = Path(__file__).parents[2] / "examples" / "one_stage.py"


def machine(speed: Callable[[Variant], float], limit: int = 32, items: int = 8) -> Callable[[Variant], Trial]:
    """Measures nothing: `items` wait at a time and `speed` says how it went."""

    def measure(variant: Variant) -> Trial:
        size = variant.batch_sizes.get("forward", limit)
        rate = speed(variant)
        if not rate:
            return Trial(variant, problem="out of memory")
        stages = {"forward": StageLoad(mean_batch=min(items, size), busy=1.0)}
        result = LevelResult(32, 1, {}, rate, 1.0, 1.0, 1.0, stages, None)
        return Trial(variant, result, result, {"forward": size})

    return measure


def test_defaults_win_when_nothing_is_clearly_faster() -> None:
    best, trials = tune(machine(lambda variant: 109 if variant.options else 100), max_api_servers=3)
    assert best is trials[0]
    assert [trial.variant.options for trial in trials] == [
        [],
        ["--engine", "process"],
        ["--api-server-count", "2"],
    ]


def test_api_servers_are_added_while_they_help() -> None:
    speeds = {1: 100, 2: 170, 3: 200, 4: 205}
    best, trials = tune(machine(lambda variant: speeds[variant.api_servers]), max_api_servers=8)
    assert best.variant.options == ["--api-server-count", "3"]
    assert max(trial.variant.api_servers for trial in trials) == 4


def test_full_batches_grow_until_the_server_fails() -> None:
    def speed(variant: Variant) -> float:
        size = variant.batch_sizes.get("forward", 8)
        return 0 if size > 32 else 100 * size

    best, trials = tune(machine(speed, limit=8, items=1000), max_api_servers=0)
    assert best.variant.options == ["--max-batch-size", "forward=32"]
    assert trials[-1].problem == "out of memory"


def test_batches_that_are_not_full_are_left_alone() -> None:
    _, trials = tune(machine(lambda _: 100, limit=32, items=20), max_api_servers=0)
    assert len(trials) == 1


def test_server_that_does_not_start_is_an_error() -> None:
    with pytest.raises(BenchError, match="out of memory"):
        _ = tune(machine(lambda _: 0), max_api_servers=1)


def run(*arguments: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "anybatch.cli", "tune", *arguments]
    return subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)


def test_command_prints_how_to_serve_the_model(tmp_path: Path) -> None:
    text = tmp_path / "a.txt"
    _ = text.write_text("a great day")
    options = ["--max-pending", "64"]
    result = run(str(EXAMPLE), str(text), *options, "--clients", "4", "--seconds", "0.2")
    assert result.returncode == 0, result.stderr
    assert "defaults" in result.stdout
    assert f"anybatch serve {EXAMPLE} --max-pending 64" in result.stdout


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ([str(EXAMPLE)], "Nothing to send"),
        ([str(EXAMPLE), "missing.jpg"], "missing.jpg"),
        ([str(EXAMPLE), "--input", "a", "--weights", "a.pt"], "Unknown option --weights"),
        ([str(EXAMPLE), "--input", "a", "--param", "cnof=1", "--seconds", "0.1"], "cnof"),
    ],
)
def test_wrong_arguments_are_explained(arguments: list[str], message: str) -> None:
    result = run(*arguments)
    assert result.returncode == 1
    assert message in result.stderr
    assert "Traceback" not in result.stderr
