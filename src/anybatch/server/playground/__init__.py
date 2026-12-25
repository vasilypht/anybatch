"""The page at ``/playground``: try the served model by hand, in a browser.

The page is static and knows nothing about the model until it reads
``/openapi.json``, which is public anyway. Requests go through the same API as
those of any other client, with the API key typed into the page, so the page
opens no other way to the model.

Its files are written by hand and served as they are: there is no build step,
and nothing is loaded from other hosts, so it works without internet access.
"""

from pathlib import Path

from fastapi import FastAPI, Response

# URL path, file next to this module, and media type.
_FILES = (
    ("/playground", "index.html", "text/html"),
    ("/playground/app.css", "app.css", "text/css"),
    ("/playground/app.js", "app.js", "text/javascript"),
)
# The page has a field for the API key. Only its own files may run in it, it
# may talk only to this server, and other sites cannot put it in a frame.
# blob: is for previews of the images chosen by the user.
_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src blob:; "
        + "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    # After an upgrade of the server, an old script would meet a new page.
    "Cache-Control": "no-cache",
}


def add_playground(app: FastAPI) -> None:
    """Serve the page from an application.

    Parameters
    ----------
    app : FastAPI
        Application with an inference endpoint, described in its OpenAPI
        document. The routes added here are left out of that document.
    """
    for path, name, media_type in _FILES:
        _add_file(app, path, (Path(__file__).parent / name).read_bytes(), media_type)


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
