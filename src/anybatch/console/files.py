"""Saving results: the end of the path says in which form.

The forms::

result.jsonl   everything, one line per input, as in ``data`` of the HTTP API
result.txt     what the terminal shows, such as the recognized text
result.jpg     the image with boxes, polygons, and masks
results/       such an image for each input, and results.jsonl
"""

import colorsys
import math
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self, TextIO, cast

import numpy as np
import numpy.typing as npt
from PIL import Image as PilImage
from PIL import ImageDraw, ImageFont
from rich.console import Console

from anybatch.console.inputs import Item
from anybatch.console.session import Result, Session
from anybatch.console.view import show_result
from anybatch.errors import InvalidInputError

_PICTURES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_SUFFIXES = _PICTURES | {"", ".jsonl", ".txt"}
_MASK_OPACITY = 0.35

type _Point = tuple[float, float]


class ResultWriter:
    """Writes results to a file or a folder, each as soon as it is there.

    So a run that is interrupted leaves what was computed until then. A file
    that exists is replaced. Use it as a context manager.

    Parameters
    ----------
    session : Session
        Knows how to decode the images.
    path : Path
        A path without a suffix is a folder, created if it is missing.
    items : Sequence[Item]
        Inputs whose results will be written.

    Attributes
    ----------
    path : Path
        Where the results go, with ``~`` replaced.

    Raises
    ------
    InvalidInputError
        If the path has an unknown suffix or cannot hold that many results, or
        an input would be overwritten. Nothing is written then.
    """

    def __init__(self, session: Session, path: Path, items: Sequence[Item]) -> None:
        self.path: Path = path.expanduser()
        self._session: Session = session
        self._has_names: bool = len(items) > 1
        self._suffix: str = "" if self.path.is_dir() else self.path.suffix.lower()
        self._lines: TextIO | None = None
        self._taken: set[str] = set()
        if self._suffix not in _SUFFIXES:
            raise InvalidInputError(f"Cannot save as {self._suffix}; use .jsonl, .txt, .jpg, .png, .webp, or a folder.")
        if self._suffix in _PICTURES and len(items) > 1:
            raise InvalidInputError(f"There are {len(items)} inputs; name a folder to save the pictures in.")
        sources = {item.path.resolve() for item in items if item.path is not None}
        if self._suffix:
            is_input = self.path.resolve() in sources
        else:
            # Pictures get the names of the inputs.
            is_input = self.path.resolve() in {source.parent for source in sources}
        if is_input:
            raise InvalidInputError(f"Saving to {self.path} could overwrite the inputs; choose another place.")

    def __enter__(self) -> Self:
        """Create the file or the folder.

        Returns
        -------
        Self
            The writer.
        """
        folder = self.path.parent if self._suffix else self.path
        folder.mkdir(parents=True, exist_ok=True)
        if self._suffix not in _PICTURES:
            self._lines = (self.path if self._suffix else folder / "results.jsonl").open("w", encoding="utf-8")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the file.

        Parameters
        ----------
        exc_type : type[BaseException] | None
            Type of the exception that left the block, if any.
        exc : BaseException | None
            The exception itself.
        traceback : TracebackType | None
            Its traceback.
        """
        if self._lines is not None:
            self._lines.close()

    def write(self, result: Result) -> None:
        """Write one result.

        Parameters
        ----------
        result : Result
            The next result, in the order of the inputs.

        Raises
        ------
        InvalidInputError
            If a picture was asked for and there is nothing to draw.
        """
        if self._suffix in _PICTURES:
            if result.error is not None:
                return
            picture = _draw_result(self._session, result)
            if picture is None:
                raise InvalidInputError("There is nothing to draw on an image; save as .jsonl or .txt.")
            picture.save(self.path)
            return
        if self._suffix == ".txt":
            # Wide, because a table that does not fit would lose its ends.
            console = Console(file=self._lines, width=1000, color_system=None, force_terminal=False)
            show_result(console, result, has_name=self._has_names)
        elif self._lines is not None:
            _ = self._lines.write(result.to_json() + "\n")
        if self._lines is not None:
            self._lines.flush()
        if not self._suffix and result.item.path is not None:
            picture = _draw_result(self._session, result)
            if picture is not None:
                picture.save(self.path / self._choose_name(result.item.path))

    def _choose_name(self, source: Path) -> str:
        """Name the picture of an input.

        Parameters
        ----------
        source : Path
            The input.

        Returns
        -------
        str
            Its name, with a number if an image of another folder has the
            same, and as PNG if the format is not one for pictures.
        """
        suffix = source.suffix if source.suffix.lower() in _PICTURES else ".png"
        name, number = f"{source.stem}{suffix}", 2
        # Some file systems do not tell upper case from lower case.
        while name.lower() in self._taken:
            name, number = f"{source.stem}-{number}{suffix}", number + 1
        self._taken.add(name.lower())
        return name


def _is_drawable(session: Session, result: Result) -> bool:
    """Tell whether a result has a picture.

    Parameters
    ----------
    session : Session
        Knows whether the model takes images.
    result : Result
        One result.

    Returns
    -------
    bool
        Whether it has a list whose items all have a place on the image. The
        list may be empty: a photo on which nothing was found has a picture.
    """
    if not session.reader.takes_images or not result.item.is_file or result.error is not None:
        return False
    lists = [value for value in result.entry.values() if isinstance(value, list)]
    return any(all(_outline(item) is not None for item in items) for items in lists)


def _draw_result(session: Session, result: Result) -> PilImage.Image | None:
    """Draw a result over its image.

    Parameters
    ----------
    session : Session
        Knows how to decode the image.
    result : Result
        One result.

    Returns
    -------
    PilImage.Image | None
        ``None`` if there is nothing to draw, such as for a classifier.
    """
    if not _is_drawable(session, result):
        return None
    # The decoder of the model, so that the rotation is the one the boxes refer
    # to. Not the parser of the engine, which may decode a smaller image.
    decoder = session.reader.image_decoder
    assert decoder is not None, "_is_drawable() checks it"
    pixels = cast(npt.NDArray[np.uint8], decoder.decode(result.item.read()))
    return draw_regions(PilImage.fromarray(pixels), result.entry)


def draw_regions(image: PilImage.Image, entry: Mapping[str, object]) -> PilImage.Image:
    """Draw everything in a result that has a place on the image.

    Parameters
    ----------
    image : PilImage.Image
        RGB image; not changed.
    entry : Mapping[str, object]
        Entry of ``data``.

    Returns
    -------
    PilImage.Image
        New image of the same size.
    """
    found = [item for value in entry.values() if isinstance(value, list) for item in value]
    regions = [(cast(Mapping[str, object], item), outline) for item in found if (outline := _outline(item))]
    picture = image.copy()
    # Lines and letters keep their share of the picture on a large photo.
    unit = max(1.0, max(image.size) / 800)
    for item, _ in regions:
        mask = _mask(item.get("mask"), image.size)
        if mask is not None:
            picture.paste(_color(item), mask=mask)
    draw = ImageDraw.Draw(picture)
    font = ImageFont.load_default(round(13 * unit))
    for item, outline in regions:
        # joint: without it, thick lines have gaps at the corners.
        draw.line([*outline, *outline[:2]], fill=_color(item), width=round(2.5 * unit), joint="curve")
    for item, outline in regions:
        # Recognized text would hide the image, so only classes are written.
        if "label" not in item:
            continue
        score = item.get("score")
        tag = f"{item['label']} {score:.2f}" if isinstance(score, float) else str(item["label"])
        left, top, right, bottom = draw.textbbox((0, 0), tag, font=font)
        width, height = right - left + 8 * unit, bottom - top + 8 * unit
        x = max(0.0, min(min(x for x, _ in outline), image.width - width))
        y = max(0.0, min(min(y for _, y in outline), image.height - height))
        draw.rectangle((x, y, x + width, y + height), fill=_color(item))
        draw.text((x + 4 * unit - left, y + 4 * unit - top), tag, fill="white", font=font)
    return picture


def _outline(item: object) -> list[_Point] | None:
    """Find the place of an item on the image.

    Parameters
    ----------
    item : object
        Item of a list in a result.

    Returns
    -------
    list[_Point] | None
        Corners of its ``polygon`` or ``box``; ``None`` if it has neither.
    """
    if not isinstance(item, dict):
        return None
    polygon, box = item.get("polygon"), item.get("box")
    if isinstance(polygon, list) and len(polygon) > 2 and all(_are_numbers(point, 2) for point in polygon):
        return [(x, y) for x, y in polygon]
    if isinstance(box, list) and _are_numbers(box, 4):
        x1, y1, x2, y2 = box
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return None


def _are_numbers(value: object, count: int) -> bool:
    """Check a list of coordinates.

    Parameters
    ----------
    value : object
        Value from JSON.
    count : int
        Expected length.

    Returns
    -------
    bool
        Whether it is a list of that many finite numbers.
    """
    return (
        isinstance(value, list)
        and len(value) == count
        and all(isinstance(number, int | float) and math.isfinite(number) for number in value)
    )


def _mask(mask: object, size: tuple[int, int]) -> PilImage.Image | None:
    """Turn the mask of a detection into an image.

    Parameters
    ----------
    mask : object
        Field ``mask``: polygons, or run lengths by columns as in COCO.
    size : tuple[int, int]
        Width and height of the image.

    Returns
    -------
    PilImage.Image | None
        Opacity of every pixel; ``None`` if there is no mask to draw.
    """
    if not isinstance(mask, dict):
        return None
    opacity = round(255 * _MASK_OPACITY)
    if mask.get("format") == "polygon":
        canvas = PilImage.new("L", size)
        draw = ImageDraw.Draw(canvas)
        for points in mask["points"]:
            if len(points) > 2:
                draw.polygon([(x, y) for x, y in points], fill=opacity)
        return canvas
    if mask.get("format") == "rle" and tuple(mask["size"]) == (size[1], size[0]):
        # Runs of background and object alternate, starting with background.
        values = np.zeros(len(mask["counts"]), dtype=np.uint8)
        values[1::2] = opacity
        return PilImage.fromarray(np.repeat(values, mask["counts"]).reshape(size).T)
    return None


def _color(item: Mapping[str, object]) -> tuple[int, int, int]:
    """Choose a color for a class.

    Parameters
    ----------
    item : Mapping[str, object]
        Item with or without a ``label``.

    Returns
    -------
    tuple[int, int, int]
        The same for a class on every picture, and dark enough for white text.
    """
    hue = zlib.crc32(str(item.get("label", "")).encode()) % 360 / 360
    red, green, blue = colorsys.hls_to_rgb(hue, 0.36, 0.75)
    return round(red * 255), round(green * 255), round(blue * 255)
