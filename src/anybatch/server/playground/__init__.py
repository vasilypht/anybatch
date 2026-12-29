"""The page at ``/playground``: try the served model by hand, in a browser.

The page is static and knows nothing about the model until it reads
``/openapi.json``, which is public anyway. Requests go through the same API as
those of any other client, with the API key typed into the page, so the page
opens no other way to the model.

Its files are written by hand and served as they are: there is no build step,
and nothing is loaded from other hosts, so it works without internet access.
"""

import mimetypes
from collections.abc import Mapping
from pathlib import Path

from fastapi import FastAPI, Response
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse, JSONResponse

from anybatch.config import ConfigError

# URL path, file next to this module, and media type.
_FILES = (
    ("/playground", "index.html", "text/html"),
    ("/playground/app.css", "app.css", "text/css"),
    ("/playground/app.js", "app.js", "text/javascript"),
    ("/playground/form.js", "form.js", "text/javascript"),
    ("/playground/result.js", "result.js", "text/javascript"),
    ("/playground/snippets.js", "snippets.js", "text/javascript"),
)
# The page has a field for the API key. Only its own files may run in it, it
# may talk only to this server, and other sites cannot put it in a frame.
# blob: is for previews of the images chosen by the user.
_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' blob:; media-src blob:; "
        + "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    # After an upgrade of the server, an old script would meet a new page.
    "Cache-Control": "no-cache",
}
# The page shows them all, and a directory with a whole dataset is a mistake.
_MAX_EXAMPLES = 50


def add_playground(app: FastAPI, examples: Mapping[str, Path]) -> None:
    """Serve the page from an application.

    Parameters
    ----------
    app : FastAPI
        Application with an inference endpoint, described in its OpenAPI
        document. The routes added here are left out of that document.
    examples : Mapping[str, Path]
        Files the page offers as inputs, by name, in the order to show them.
    """
    for path, name, media_type in _FILES:
        _add_file(app, path, (Path(__file__).parent / name).read_bytes(), media_type)

    async def list_examples() -> Response:
        """List the examples.

        Returns
        -------
        Response
            Their names under ``data``.
        """
        return JSONResponse({"data": list(examples)}, headers=_HEADERS)

    async def send_example(name: str) -> Response:
        """Send one example.

        Parameters
        ----------
        name : str
            Its name in the list. Looked up, never joined to a path, so no
            other file can be reached.

        Returns
        -------
        Response
            Content of the file.

        Raises
        ------
        HTTPException
            With status 404, if there is no such example.
        """
        path = examples.get(name)
        if path is None or not path.is_file():
            raise HTTPException(404, "There is no such example.")
        media_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        # As an attachment, an HTML file among the examples is not opened as a
        # page of this server, next to the API key.
        return FileResponse(path, media_type=media_type, filename=name, headers=_HEADERS)

    app.add_api_route("/playground/examples", list_examples, methods=["GET"], include_in_schema=False)
    app.add_api_route("/playground/examples/{name}", send_example, methods=["GET"], include_in_schema=False)


def find_examples(directory: Path | None) -> dict[str, Path]:
    """Find the files in a directory of examples.

    Parameters
    ----------
    directory : Path | None
        The directory; ``None`` for no examples.

    Returns
    -------
    dict[str, Path]
        Files by name, sorted. Hidden files and subdirectories are left out.
        Files added later appear after a restart.

    Raises
    ------
    ConfigError
        If it is not a readable directory, or has too many files.
    """
    if directory is None:
        return {}
    try:
        files = sorted(path for path in directory.iterdir() if path.is_file() and not path.name.startswith("."))
    except OSError as exc:
        raise ConfigError(f"playground_examples: {directory} is not a readable directory.") from exc
    if len(files) > _MAX_EXAMPLES:
        raise ConfigError(
            f"playground_examples: {directory} has {len(files)} files; the page shows at most {_MAX_EXAMPLES}."
        )
    return {path.name: path for path in files}


def _add_file(app: FastAPI, path: str, content: bytes, media_type: str) -> None:
    """Serve one file from memory.

    Parameters
    ----------
    app : FastAPI
        Application to extend.
    path : str
        URL path.
    content : bytes
        Content of the file.
    media_type : str
        Its type.
    """

    async def send_file() -> Response:
        """Send the file.

        Returns
        -------
        Response
            The content, with the headers that protect the page.
        """
        return Response(content, media_type=media_type, headers=_HEADERS)

    app.add_api_route(path, send_file, methods=["GET"], include_in_schema=False)
