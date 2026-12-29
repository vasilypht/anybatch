"""``anybatch tune``: the search on made-up speeds and answers, and one real run."""

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from anybatch.bench import BenchError, LevelResult, StageLoad
from anybatch.switches import Switch
from anybatch.tune import Advice, Trial, Tuning, Variant, tune

EXAMPLE = Path(__file__).parents[2] / "examples" / "one_stage.py"


GRAPHS = Switch("--cuda-graphs", replaces=("--tensorrt",))
HALF = Switch("--half", changes_answers=True)
TENSORRT = Switch("--tensorrt", changes_answers=True, replaces=("--cuda-graphs",))
NO_PACKING = Switch("--no-packing", needs="--half")


def machine(
    speed: Callable[[Variant], float],
    limit: int = 32,
    items: int = 8,
    answers: Callable[[Variant], list[object | None]] = lambda _: ["cat", "dog"],
) -> Callable[[Variant], Trial]:
    """Measures nothing: `items` wait at a time, and `speed` and `answers` say how it went."""

    def measure(variant: Variant) -> Trial:
        size = variant.batch_sizes.get("forward", limit)
        rate = speed(variant)
        if not rate:
            return Trial(variant, problem="out of memory")
        stages = {"forward": StageLoad(mean_batch=min(items, size), busy=1.0)}
        result = LevelResult(32, 1, {}, rate, 1.0, 1.0, 1.0, stages, None)
        return Trial(variant, result, result, {"forward": size}, answers=answers(variant))

    return measure


def product(**gains: float) -> Callable[[Variant], float]:
    """Speed of options that do not influence each other; `cuda_graphs=1.3` is 30% more."""

    def speed(variant: Variant) -> float:
        value = 100.0
        for option in variant.switches:
            value *= gains.get(option.removeprefix("--").replace("-", "_"), 1.0)
        return value

    return speed


def advice_on(tuning: Tuning, option: str) -> Advice:
    return next(item for item in tuning.advice if item.option.startswith(option))


def test_defaults_win_when_nothing_is_clearly_faster() -> None:
    tuning = tune(machine(lambda variant: 109 if variant.options else 100), max_api_servers=3)
    assert tuning.careful is tuning.fastest is tuning.trials[0]
    assert [trial.variant.options for trial in tuning.trials] == [
        [],
        ["--engine", "process"],
        ["--api-server-count", "2"],
    ]


def test_api_servers_are_added_while_they_help() -> None:
    speeds = {1: 100, 2: 170, 3: 200, 4: 205}
    tuning = tune(machine(lambda variant: speeds[variant.api_servers]), max_api_servers=8)
    assert tuning.fastest.variant.options == ["--api-server-count", "3"]
    assert max(trial.variant.api_servers for trial in tuning.trials) == 4


def test_full_batches_grow_until_the_server_fails() -> None:
    def speed(variant: Variant) -> float:
        size = variant.batch_sizes.get("forward", 8)
        return 0 if size > 32 else 100 * size

    tuning = tune(machine(speed, limit=8, items=1000), max_api_servers=0)
    assert tuning.fastest.variant.options == ["--max-batch-size", "forward=32"]
    assert tuning.trials[-1].problem == "out of memory"


def test_batches_that_are_not_full_are_left_alone() -> None:
    tuning = tune(machine(lambda _: 100, limit=32, items=20), max_api_servers=0)
    assert len(tuning.trials) == 1


def test_options_that_may_change_answers_are_recommended_apart() -> None:
    measure = machine(product(cuda_graphs=1.3, half=1.5))
    tuning = tune(measure, max_api_servers=0, switches=[GRAPHS, HALF])
    assert tuning.careful.variant.options == ["--cuda-graphs"]
    assert tuning.fastest.variant.options == ["--cuda-graphs", "--half"]
    half = advice_on(tuning, "--half")
    assert half.is_wanted
    assert half.gain == pytest.approx(0.5)


def test_option_that_changed_an_answer_is_not_recommended_for_the_same_answers() -> None:
    measure = machine(product(cuda_graphs=1.3), answers=lambda variant: ["cat", "cow" if variant.switches else "dog"])
    tuning = tune(measure, max_api_servers=0, switches=[GRAPHS])
    assert tuning.careful is tuning.trials[0]
    assert tuning.fastest.variant.options == ["--cuda-graphs"]
    assert advice_on(tuning, "--cuda-graphs").same == (1, 2)


def test_difference_that_batches_make_by_chance_does_not_count_against_an_option() -> None:
    def answers(variant: Variant) -> list[object | None]:
        return [*["cat"] * 127, "cow" if variant.switches else "dog"]

    tuning = tune(machine(product(cuda_graphs=1.3), answers=answers), max_api_servers=0, switches=[GRAPHS])
    assert tuning.careful.variant.options == ["--cuda-graphs"]


def test_options_that_exclude_each_other_replace_each_other() -> None:
    tuning = tune(machine(product(cuda_graphs=1.3, tensorrt=2.0)), max_api_servers=0, switches=[GRAPHS, HALF, TENSORRT])
    assert tuning.careful.variant.options == ["--cuda-graphs"]
    assert tuning.fastest.variant.options == ["--tensorrt"]
    assert advice_on(tuning, "--cuda-graphs").verdict == "only if the answers must stay the same"
    assert not any({"--cuda-graphs", "--tensorrt"} <= set(trial.variant.switches) for trial in tuning.trials)


def test_advice_names_the_option_that_is_faster_instead() -> None:
    tuning = tune(machine(product(tensorrt=2.0)), max_api_servers=0, switches=[GRAPHS, TENSORRT])
    assert advice_on(tuning, "--cuda-graphs").verdict == "leave off: --tensorrt is faster"


def test_option_without_a_gain_is_tried_again_once_something_else_is_no_longer_the_limit() -> None:
    def speed(variant: Variant) -> float:
        network = 300 if "--half" in variant.switches else 100
        rest = 300 if "--cuda-graphs" in variant.switches else 150
        return min(network, rest)

    tuning = tune(machine(speed), max_api_servers=0, switches=[GRAPHS, HALF])
    assert tuning.careful is tuning.trials[0]
    assert tuning.fastest.variant.options == ["--half", "--cuda-graphs"]


def test_option_that_a_later_one_made_useless_is_dropped() -> None:
    def speed(variant: Variant) -> float:
        return 200 if "--half" in variant.switches else 130 if "--cuda-graphs" in variant.switches else 100

    tuning = tune(machine(speed), max_api_servers=0, switches=[GRAPHS, HALF])
    assert tuning.fastest.variant.options == ["--half"]
    assert not advice_on(tuning, "--cuda-graphs").is_wanted


def test_option_that_needs_another_is_tried_only_with_it() -> None:
    without = tune(machine(product(half=1.0)), max_api_servers=0, switches=[HALF, NO_PACKING])
    assert not any("--no-packing" in trial.variant.switches for trial in without.trials)
    assert "only matters with --half" in advice_on(without, "--no-packing").verdict
    with_it = tune(machine(product(half=2.0, no_packing=1.2)), max_api_servers=0, switches=[HALF, NO_PACKING])
    assert with_it.fastest.variant.options == ["--half", "--no-packing"]


def test_option_that_stops_the_server_is_reported_and_left_out() -> None:
    tuning = tune(machine(product(half=0.0)), max_api_servers=0, switches=[HALF])
    assert tuning.fastest is tuning.trials[0]
    assert advice_on(tuning, "--half").verdict == "failed: out of memory"


def test_machine_that_became_faster_meanwhile_is_noticed() -> None:
    speeds = iter([100, 150, 150])
    tuning = tune(machine(lambda _: next(speeds)), max_api_servers=0, switches=[HALF])
    assert tuning.fastest.variant.options == ["--half"]
    assert tuning.drift == pytest.approx(0.5)


def test_no_variant_is_measured_twice() -> None:
    tuning = tune(
        machine(product(cuda_graphs=1.3, half=1.5), limit=8), max_api_servers=3, switches=[GRAPHS, HALF, TENSORRT]
    )
    tried = [frozenset(trial.variant.options) for trial in tuning.trials]
    assert len(tried) == len(set(tried))


def test_server_that_does_not_start_is_an_error() -> None:
    with pytest.raises(BenchError, match="out of memory"):
        _ = tune(machine(lambda _: 0), max_api_servers=1)


def run(*arguments: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-m", "anybatch.cli", "tune", *arguments]
    return subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)


def test_command_prints_how_to_serve_the_model(tmp_path: Path) -> None:
    text = tmp_path / "a.txt"
    _ = text.write_text("a great day")
    options = ["--max-pending", "64"]
    result = run(str(EXAMPLE), str(text), *options, "--clients", "4", "--seconds", "0.2")
    assert result.returncode == 0, result.stderr
    assert "defaults" in result.stdout
    assert f"anybatch serve {EXAMPLE} --max-pending 64" in result.stdout


def test_settings_of_the_operator_are_not_varied() -> None:
    result = run(str(EXAMPLE), "--input", "a", "--clients", "2", "--seconds", "0.1", "--engine", "thread")
    assert result.returncode == 0, result.stderr
    assert "process" not in result.stderr
    assert "set by you" in result.stdout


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
