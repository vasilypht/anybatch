# Python examples

## Single-file CLI with Typer and Rich

Keep argument parsing, file I/O, and terminal output in `main()`. The pure `count_words()` function can be called directly in a unit test.

Save this example as `transcript_summary.py`.

```python
"""Print the number of words in a transcript file.

Usage::

    uv run --with typer --with rich python transcript_summary.py transcript.txt
"""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console


def count_words(transcript: str) -> int:
    """Count whitespace-separated words in `transcript`.

    Parameters
    ----------
    transcript : str
        Transcript text; line breaks count as separators.

    Returns
    -------
    int
        Number of words; 0 for an empty or blank text.
    """
    return len(transcript.split())


def main(
    transcript_path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)],
) -> None:
    """Read the transcript at `transcript_path` and print its word count.

    Parameters
    ----------
    transcript_path : Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)]
        Path to a UTF-8 text file; Typer rejects a missing path or a directory.

    Raises
    ------
    typer.Exit
        With code 1 if the file cannot be read or is not valid UTF-8.
    """
    try:
        transcript = transcript_path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        Console(stderr=True).print(f"Could not read transcript: {error}", markup=False)
        raise typer.Exit(code=1) from error

    Console().print(f"Words: {count_words(transcript)}")


if __name__ == "__main__":
    typer.run(main)
```

```bash
printf 'one two three\n' > transcript.txt
uv run --with typer --with rich python transcript_summary.py transcript.txt
```

Expected output is `Words: 3`.

## One OCR operation with two entry points

These snippets assume the project already provides `detect_fields(document_id: str) -> list[str]` in `ocr/pipeline.py`. The operation returns the names of detected fields. The HTTP route and the queue task call that operation independently.

| Module | Responsibility |
| --- | --- |
| `ocr/pipeline.py` | Detect fields for a document. |
| `ocr/routes.py` | Expose synchronous detection through HTTP. |
| `ocr/tasks.py` | Run detection as a Celery task. |

`ocr/routes.py`

```python
"""HTTP entry point for field detection; the work is in ``pipeline``."""

from fastapi import APIRouter

from .pipeline import detect_fields

router = APIRouter()


@router.post("/documents/{document_id}/fields/detect")
def detect_document_fields(document_id: str) -> list[str]:
    """Detect fields in a document within the request.

    Parameters
    ----------
    document_id : str
        Identifier of a stored document.

    Returns
    -------
    list[str]
        Names of the detected fields.
    """
    return detect_fields(document_id)
```

`ocr/tasks.py`

```python
"""Queue entry point for field detection; the work is in ``pipeline``."""

from celery import shared_task

from .pipeline import detect_fields


@shared_task
def celery_detect_fields(document_id: str) -> list[str]:
    """Detect fields in a document as a background job.

    Parameters
    ----------
    document_id : str
        Identifier of a stored document.

    Returns
    -------
    list[str]
        Names of the detected fields, stored as the task result.
    """
    return detect_fields(document_id)
```

Use the direct HTTP route when the operation fits the request's latency budget. When HTTP should start a long-running job, enqueue the Celery task from the route and return the job ID.
