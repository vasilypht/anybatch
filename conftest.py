"""Pytest settings for the tests and for the doctests in ``src``."""

import importlib.util
from collections.abc import Generator

import pytest
from structlog.testing import capture_logs


@pytest.fixture(autouse=True)
def quiet_logs() -> Generator[None, None, None]:
    """Keep log lines out of doctest output, which is compared literally.

    Yields
    ------
    None
        Nothing; logs are captured and dropped.
    """
    with capture_logs():
        yield


# Without the extras, the presets and their tests cannot be imported. Running
# `pytest -m integration` then finds no tests and fails, rather than passing.
collect_ignore_glob = (
    [] if importlib.util.find_spec("torch") else ["src/anybatch/presets/[a-z]*.py", "tests/integration/*"]
)
