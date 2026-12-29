"""When the tests of ``--compile`` can run."""

from importlib.metadata import version

import pytest
from packaging.version import Version

# With the lowest versions that the presets support, PyTorch cannot compile the
# code of these libraries, and the server says so at the start.
_TESTED = {"torch": "2.9", "transformers": "5.27", "sentence-transformers": "6.3"}

needs_compiler = pytest.mark.skipif(
    any(Version(version(name)) < Version(oldest) for name, oldest in _TESTED.items()),
    reason=f"--compile is tested from these versions on: {_TESTED}",
)
COMPILE_OR_NOT = [pytest.param(False, id="as is"), pytest.param(True, id="compiled", marks=needs_compiler)]
