"""Which options ``anybatch tune`` tries for a preset, and why not the others."""

import inspect

import pytest

from anybatch.presets import PRESETS
from anybatch.switches import CHOICES, SWITCHES, choose_switches


def names(preset: str, given: dict[str, object] | None = None, photo_side: int = 0) -> list[str]:
    to_try, _ = choose_switches(preset, given or {}, has_gpu=True, photo_side=photo_side)
    return [switch.option for switch in to_try]


@pytest.mark.parametrize("preset", SWITCHES)
def test_presets_have_the_options(preset: str) -> None:
    accepted = {*inspect.signature(PRESETS[preset].factory()).parameters, "prepare_ahead"}
    assert {switch.name for switch in SWITCHES[preset]} <= accepted
    assert {option.removeprefix("--").replace("-", "_") for option in CHOICES.get(preset, {})} <= accepted


def test_without_a_gpu_only_options_for_the_cpu_are_left() -> None:
    to_try, skipped = choose_switches("yolo", {}, has_gpu=False, photo_side=4000)
    assert [switch.option for switch in to_try] == ["--fast-decode"]
    assert skipped["--half"] == "needs an NVIDIA GPU"


def test_models_of_the_user_have_none() -> None:
    assert choose_switches(None, {}, has_gpu=True, photo_side=4000) == ([], {})


@pytest.mark.parametrize("value", ["true", "false", False])
def test_options_of_the_operator_stay(value: object) -> None:
    assert "--half" not in names("timm", {"half": value})


def test_option_that_excludes_one_of_the_operator_is_not_tried() -> None:
    assert "--cuda-graphs" in names("yolo", {"tensorrt": "false"})
    assert "--cuda-graphs" not in names("yolo", {"tensorrt": "true"})


def test_option_that_needs_another_follows_the_operator() -> None:
    assert "--no-packing" not in names("embeddings", {"half": "false"})
    to_try, _ = choose_switches("embeddings", {"half": "true"}, has_gpu=True, photo_side=0)
    assert next(switch for switch in to_try if switch.option == "--no-packing").needs is None


def test_large_photos_are_needed_for_fast_decode() -> None:
    assert "--fast-decode" not in names("paddleocr", photo_side=1920)
    assert "--fast-decode" in names("paddleocr", photo_side=4000)
