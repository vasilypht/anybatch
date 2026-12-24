"""Pytest settings for the tests and for the doctests in ``src``."""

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
