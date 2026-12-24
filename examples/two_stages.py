"""An OCR-shaped model: two stages, request parameters, and CPU work.

A "page" is a string with lines separated by ``/``, and "recognition" is
upper-casing, so the example needs no weights. The flow is that of a real OCR
model: find the lines, cut them out, read them. Lines of all pages in flight
are recognized together::

    uv run python examples/two_stages.py
"""

import asyncio
from typing import override

import anybatch as ab


class OcrParams(ab.Params):
    """Parameters a client may send with a page.

    Attributes
    ----------
    min_length : int
        Drop lines shorter than this many characters.
    """

    min_length: int = 1


def width_bucket(line: str) -> int:
    """Group lines of similar width, so that little of a batch is padding.

    Parameters
    ----------
    line : str
        Line to recognize.

    Returns
    -------
    int
        Width rounded down to a multiple of 16.
    """
    return len(line) // 16


def crop(page: str, boxes: list[tuple[int, int]]) -> list[str]:
    """Cut the lines out of a page.

    Parameters
    ----------
    page : str
        The page.
    boxes : list[tuple[int, int]]
        Start and end of each line.

    Returns
    -------
    list[str]
        Lines in the order of `boxes`.
    """
    return [page[start:end] for start, end in boxes]


class ToyOcr(ab.Model[str, OcrParams]):
    """Detects the lines of a page, then recognizes them."""

    task = "ocr"

    @ab.batched(max_batch_size=8)
    def detect(self, pages: list[str]) -> list[list[tuple[int, int]]]:
        """Find the lines on each page.

        Parameters
        ----------
        pages : list[str]
            One page per request.

        Returns
        -------
        list[list[tuple[int, int]]]
            Start and end of the lines of each page.
        """
        found: list[list[tuple[int, int]]] = []
        for page in pages:
            boxes: list[tuple[int, int]] = []
            start = 0
            for line in page.split("/"):
                boxes.append((start, start + len(line)))
                start += len(line) + 1
            found.append(boxes)
        return found

    @ab.batched(max_batch_size=64, key=width_bucket)
    def recognize(self, lines: list[str]) -> list[str]:
        """Read a batch of lines.

        Parameters
        ----------
        lines : list[str]
            Lines of similar width, from any pages.

        Returns
        -------
        list[str]
            Text of each line.
        """
        return [line.upper() for line in lines]

    @override
    async def run(self, item: str, params: OcrParams) -> dict[str, object]:
        """Read one page.

        Parameters
        ----------
        item : str
            The page.
        params : OcrParams
            Parameters of this request.

        Returns
        -------
        dict[str, object]
            The full text and its lines.
        """
        boxes = await self.detect(item)
        lines = await self.offload(crop, item, boxes)
        texts = await self.recognize.map(line for line in lines if len(line) >= params.min_length)
        return {"text": "\n".join(texts), "lines": texts}


async def main() -> None:
    """Read a receipt and a letter at once and show how their lines were batched."""
    async with ab.Engine(ToyOcr()) as engine:
        receipt, letter = await asyncio.gather(
            engine.infer("milk/bread/total 12.50"),
            engine.infer("dear sir/ps/regards", {"min_length": 3}),
        )
    for result in (receipt, letter):
        print(result.output, "| largest batch:", result.stages["recognize"].largest_batch)


if __name__ == "__main__":
    asyncio.run(main())
