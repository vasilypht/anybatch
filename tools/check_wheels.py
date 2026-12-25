"""Check that installed packages work: serve the toy OCR model and call it with the client.

Run it with the Python of an environment that has only the two wheels.
"""

import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from anybatch_client import Client

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
STARTUP_SECONDS = 60
EXAMPLE = Path(__file__).parent.parent / "examples" / "two_stages.py"


def wait_until_ready(server: subprocess.Popen[bytes]) -> None:
    """Wait until the server accepts requests.

    Parameters
    ----------
    server : subprocess.Popen[bytes]
        The started server.

    Raises
    ------
    RuntimeError
        If the server exits or does not answer in `STARTUP_SECONDS`.
    """
    deadline = time.monotonic() + STARTUP_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"The server exited with code {server.returncode}")
        try:
            with urlopen(f"{URL}/health", timeout=5):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"The server did not start in {STARTUP_SECONDS} seconds")


def main() -> None:
    """Serve the example, send one request, and open the playground.

    Raises
    ------
    RuntimeError
        If the server does not start or the answer is wrong.
    """
    command = Path(sys.executable).with_name("anybatch")
    server = subprocess.Popen([command, "serve", EXAMPLE, "--port", str(PORT)])
    try:
        wait_until_ready(server)
        with Client(URL) as client:
            text = client.infer("ocr", "milk/bread").model_dump()["text"]
        if text != "MILK\nBREAD":
            raise RuntimeError(f"Unexpected answer: {text!r}")
        # Its HTML, CSS, and JS are data files, the easiest thing to lose in a wheel.
        with urlopen(f"{URL}/playground", timeout=5) as page:
            _ = page.read()
    finally:
        server.terminate()
        _ = server.wait(timeout=30)
    print("The wheels work")


if __name__ == "__main__":
    main()
