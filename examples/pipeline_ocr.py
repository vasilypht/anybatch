"""Two servers in one pipeline: find objects, cut them out, read their text.

A photo without objects is read as a whole::

    anybatch serve yolo11n.pt --port 8001
    anybatch serve paddleocr --port 8002
    uv run python examples/pipeline_ocr.py photos/*.jpg

Without photos it only prints the diagram.
"""

# pyright: reportUnusedExpression=false
# An arrow between steps, a >> b, is a statement here.

import asyncio
import io
import sys
from pathlib import Path
from typing import override

from anybatch_client import AsyncClient, Detection
from anybatch_client.pipeline import Branch, Callback, Event, Node, Outcome, Pipeline, Step
from PIL import Image


class Detect(Node):
    """Finds objects in a photo.

    Parameters
    ----------
    client : AsyncClient
        Server with a detector.
    """

    def __init__(self, client: AsyncClient) -> None:
        self.client: AsyncClient = client

    async def run(self, photo: Path) -> list[Detection]:
        """Find the objects.

        Parameters
        ----------
        photo : Path
            The photo.

        Returns
        -------
        list[Detection]
            The objects; empty if there are none.
        """
        return (await self.client.detect(photo)).detections


class Crop(Node):
    """Cuts objects out of a photo; CPU work, so it is not ``async``."""

    def run(self, photo: Path, boxes: list[Detection]) -> list[bytes]:
        """Cut the objects out.

        Parameters
        ----------
        photo : Path
            The photo.
        boxes : list[Detection]
            What was found in it.

        Returns
        -------
        list[bytes]
            A JPEG file for each object.
        """
        crops: list[bytes] = []
        with Image.open(photo) as image:
            pixels = image.convert("RGB")
        for found in boxes:
            file = io.BytesIO()
            pixels.crop(found.box).save(file, "JPEG", quality=95)
            crops.append(file.getvalue())
        return crops


class Read(Node):
    """Reads the text of an image.

    Parameters
    ----------
    client : AsyncClient
        Server with OCR.
    """

    def __init__(self, client: AsyncClient) -> None:
        self.client: AsyncClient = client

    async def run(self, image: Path | bytes) -> str:
        """Read the text.

        Parameters
        ----------
        image : Path | bytes
            The image.

        Returns
        -------
        str
            Its lines; empty if there is no text.
        """
        return (await self.client.ocr(image)).text


class Log(Callback):
    """Prints what a user of the pipeline may want to know."""

    @override
    def on_retry(self, event: Event) -> None:
        """Print a repeated attempt.

        Parameters
        ----------
        event : Event
            The failed attempt.
        """
        print(f"  {event.step}: attempt {event.attempt} failed, trying again: {event.error}")

    @override
    def on_finish(self, outcome: Outcome[object]) -> None:
        """Print a finished photo.

        Parameters
        ----------
        outcome : Outcome[object]
            Its results.
        """
        print(f"  {outcome.input}: {outcome.error or 'done'} in {outcome.seconds:.2f} s")


def has_boxes(boxes: list[Detection]) -> bool:
    """Choose the branch.

    Parameters
    ----------
    boxes : list[Detection]
        What was found in a photo.

    Returns
    -------
    bool
        Whether there is anything to cut out.
    """
    return bool(boxes)


def build(
    yolo: AsyncClient, ocr: AsyncClient, callbacks: list[Callback]
) -> tuple[Pipeline[Path], Step[list[str]], Step[str]]:
    """Put the pipeline together.

    Parameters
    ----------
    yolo : AsyncClient
        Server with a detector.
    ocr : AsyncClient
        Server with OCR.
    callbacks : list[Callback]
        Told about the progress.

    Returns
    -------
    tuple[Pipeline[Path], Step[list[str]], Step[str]]
        The pipeline and its two last steps.
    """
    flow = Pipeline("photo", Path, concurrency=32, callbacks=callbacks)

    find = flow.add(Detect(yolo), out="boxes", retries=3)
    crop = flow.add(Crop(), out="crops")
    read = flow.add(Read(ocr), each="crops", out="texts", retries=2)
    whole = flow.add(Read(ocr), inputs={"image": "photo"}, out="text", name="ReadWhole")

    flow.start >> find
    find >> Branch(has_boxes, yes=crop, no=whole)
    crop >> read

    return flow, read, whole


async def main() -> None:
    """Draw the pipeline, then read the photos from the command line."""
    async with AsyncClient("http://localhost:8001") as yolo, AsyncClient("http://localhost:8002") as ocr:
        flow, read, whole = build(yolo, ocr, [Log()])
        print(flow.draw())
        async for outcome in flow.stream(map(Path, sys.argv[1:])):
            if outcome.error is None:
                print(outcome.input, outcome.get(read) or outcome.get(whole))


if __name__ == "__main__":
    asyncio.run(main())
