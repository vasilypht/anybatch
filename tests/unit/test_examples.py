"""The examples run and batch across requests, as they claim."""

import runpy
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).parents[2] / "examples"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("one_stage.py", "{'label': 'negative', 'batch': 3}"),
        ("two_stages.py", "'lines': ['DEAR SIR', 'REGARDS']} | largest batch: 5"),
    ],
)
def test_example_prints_batched_results(name: str, expected: str, capsys: pytest.CaptureFixture[str]) -> None:
    _ = runpy.run_path(str(EXAMPLES / name), run_name="__main__")
    assert expected in capsys.readouterr().out
