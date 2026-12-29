"""Turn what a client sent into what a model takes.

The signatures of a model, or the first type argument of its base class, say
what one input is, and everything here follows from it::

    Image           JPEG, PNG, ... as bytes or base64 -> RGB array
    list[float]     JSON checked by pydantic
    str             the same
    not annotated   anything, unchecked

A type of your own works like :data:`Image`: annotate it with an
:class:`InputDecoder`, ``Audio = Annotated[Waveform, AudioDecoder()]``.
"""

import base64
import binascii
import functools
import importlib
import io
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, is_dataclass, replace
from types import ModuleType, UnionType
from typing import Annotated, Union, cast, get_args, get_origin, is_typeddict, override

import numpy as np
import numpy.typing as npt
import structlog
from PIL import Image as PilImage
from PIL import ImageOps
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic.errors import PydanticSchemaGenerationError

from anybatch.annotations import resolve_alias
from anybatch.errors import InvalidInputError

# Pillow can open dozens of formats, some through external programs such as
# Ghostscript. Clients are not trusted, so only common raster formats are read.
_IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF")
_JPEG_END = b"\xff\xd9"
_EXIF_ORIENTATION = 0x0112
# How many times smaller libjpeg can decode a file at little cost, best first.
_REDUCTIONS = (8, 4, 2)

_logger = structlog.get_logger(__name__)


class InputDecoder(ABC):
    """Converts a raw input that takes real CPU work to decode.

    Runs in the CPU pool, and the engine bounds how many decoded inputs exist
    at a time, so encoded inputs may queue without filling the memory.
    """

    def prepare(self) -> None:  # noqa: B027 - overriding it is optional
        """Get ready before the first input: import a library, warn about a missing one.

        Called once when the engine starts. Does nothing by default.
        """

    @abstractmethod
    def decode(self, raw: object) -> object:
        """Decode one input.

        Parameters
        ----------
        raw : object
            ``bytes`` of an uploaded file, a JSON value, or an input that is
            already decoded, when the engine is used from Python.

        Returns
        -------
        object
            Value to pass to ``Model.run``.

        Raises
        ------
        InvalidInputError
            If the input cannot be decoded.
        """

    def json_schema(self) -> dict[str, object]:
        """Describe the input in the API documentation.

        Returns
        -------
        dict[str, object]
            JSON schema; a base64 string by default.
        """
        return {"type": "string", "format": "byte", "description": "Base64, with or without a data: prefix."}


class ReducedImage(np.ndarray[tuple[int, ...], np.dtype[np.uint8]]):
    """An image decoded at a reduced size that remembers the full one.

    Not part of the public API yet; see :class:`anybatch.model.ShrinksImages`.

    Attributes
    ----------
    full_size : tuple[int, int]
        Height and width of the image in the file, after its EXIF rotation.
        Arrays made from this one, such as crops, do not have it.
    """

    full_size: tuple[int, int]


def full_size(image: npt.NDArray[np.uint8]) -> tuple[int, int]:
    """Read the size of an image as the client sent it.

    Parameters
    ----------
    image : npt.NDArray[np.uint8]
        What the decoder returned.

    Returns
    -------
    tuple[int, int]
        Height and width, to which boxes in a response refer.
    """
    return image.full_size if isinstance(image, ReducedImage) else (image.shape[0], image.shape[1])


@dataclass(frozen=True, slots=True)
class ImageDecoder(InputDecoder):
    """Decodes an image into an RGB array of shape ``(height, width, 3)``.

    The EXIF orientation is applied, so boxes refer to the image as people see
    it. Transparency is dropped.

    JPEG files are decoded by OpenCV if it is installed, and by Pillow
    otherwise. The pixels are the same, but Pillow takes longer. OpenCV is not
    a dependency, because its packages overwrite each other's files:
    ultralytics and easyocr install different ones.

    Attributes
    ----------
    max_pixels : int
        Larger images are rejected before decoding: a file of a few kilobytes
        can unpack to gigabytes.
    least_scale : Callable[[int, int], float] | None
        Takes the height and width of an image and returns the smallest scale
        at which the model can use it. JPEG files are then decoded 2, 4, or 8
        times smaller if that is enough, into a :class:`ReducedImage`.
    """

    max_pixels: int = 50_000_000
    least_scale: Callable[[int, int], float] | None = None

    @override
    def prepare(self) -> None:
        """Import OpenCV, or warn that decoding will be slower without it."""
        _, problem = _find_opencv()
        if problem is not None:
            _logger.warning(
                "opencv_not_available",
                reason=problem,
                hint="JPEG files are decoded with Pillow, which is slower; install opencv-python-headless",
            )

    @override
    def decode(self, raw: object) -> object:
        """Decode an image file, or pass an array through.

        Parameters
        ----------
        raw : object
            File content as ``bytes``, a base64 string, or an RGB array.

        Returns
        -------
        object
            Writable ``uint8`` array.

        Raises
        ------
        InvalidInputError
            If it is not a readable image, or has too many pixels.
        """
        if isinstance(raw, np.ndarray):
            return raw
        data = raw if isinstance(raw, bytes) else _decode_base64(raw)
        try:
            with _open_image(data) as image:
                count = image.width * image.height
                if count > self.max_pixels:
                    raise InvalidInputError(f"The image has {count} pixels; the limit is {self.max_pixels}.")
                size = image.height, image.width
                reduction = self._choose_reduction(image)
                if image.format == "JPEG" and image.mode in ("RGB", "L") and data.endswith(_JPEG_END):
                    # Without the end marker the file is cut off, and some
                    # versions of OpenCV would fill the rest with gray.
                    decoded = _decode_with_opencv(data, reduction)
                    if decoded is not None:
                        return _remember_size(decoded, size, reduction)
                if reduction > 1:
                    _ = image.draft(None, (image.width // reduction, image.height // reduction))
                # exif_transpose() and convert() copy the image even when
                # there is nothing to change.
                is_turned = image.getexif().get(_EXIF_ORIENTATION, 1) != 1
                upright = ImageOps.exif_transpose(image) if is_turned else image
                if upright.mode.startswith("I"):
                    # 16-bit grayscale: convert("RGB") would clip instead of scaling.
                    gray = (np.asarray(upright).astype(np.uint32) >> 8).astype(np.uint8)
                    return np.repeat(gray[:, :, None], 3, axis=2)
                pixels = np.array(upright if upright.mode == "RGB" else upright.convert("RGB"))
                return _remember_size(pixels, size, reduction)
        except InvalidInputError:
            raise
        except Exception as exc:
            # Pillow raises many unrelated types on damaged files.
            raise InvalidInputError("The input is not a readable image.") from exc

    def _choose_reduction(self, image: PilImage.Image) -> int:
        """Decide how many times smaller to decode an image.

        Parameters
        ----------
        image : PilImage.Image
            The image, not decoded yet.

        Returns
        -------
        int
            1 for the full size.
        """
        # MPO is a JPEG file with more pictures behind the first, as some phones write it.
        if self.least_scale is None or image.format not in ("JPEG", "MPO"):
            return 1
        # Whether EXIF turns the image is known only once it is decoded.
        scale = max(self.least_scale(image.height, image.width), self.least_scale(image.width, image.height))
        return next((times for times in _REDUCTIONS if 1 / times >= scale), 1)


def _remember_size(pixels: npt.NDArray[np.uint8], size: tuple[int, int], reduction: int) -> npt.NDArray[np.uint8]:
    """Attach the full size to an image that was decoded smaller.

    Parameters
    ----------
    pixels : npt.NDArray[np.uint8]
        Decoded image, turned as EXIF says.
    size : tuple[int, int]
        Height and width in the file, before that.
    reduction : int
        How many times smaller it was decoded.

    Returns
    -------
    npt.NDArray[np.uint8]
        A :class:`ReducedImage`, or `pixels` if they have the full size.
    """
    if reduction == 1:
        return pixels
    height, width = size
    # Not from EXIF: OpenCV and Pillow do not read the rotation from all the same places.
    is_turned = pixels.shape[:2] != (math.ceil(height / reduction), math.ceil(width / reduction))
    reduced = pixels.view(ReducedImage)
    reduced.full_size = (width, height) if is_turned else size
    return reduced


def _open_image(data: bytes) -> PilImage.Image:
    """Do the work of ``PIL.Image.open`` for the allowed formats.

    ultralytics replaces ``PIL.Image.open`` with a function that runs
    ``pip install`` when it meets a file that Pillow cannot read. Clients must
    not be able to cause that, and the replacement can happen before this module
    is imported. So the file goes to the readers of Pillow directly.

    Parameters
    ----------
    data : bytes
        Content of the file.

    Returns
    -------
    PilImage.Image
        The image, not decoded yet.

    Raises
    ------
    PilImage.UnidentifiedImageError
        If the file is in none of the allowed formats. A damaged file of such a
        format raises whatever its reader does.
    """
    _ = PilImage.init()
    for name in _IMAGE_FORMATS:
        read, accepts = PilImage.OPEN[name]
        # A string is the reason why this build of Pillow cannot read the format.
        if accepts is None or accepts(data[:16]) is True:
            return read(io.BytesIO(data), "")
    raise PilImage.UnidentifiedImageError


@functools.cache
def _find_opencv() -> tuple[ModuleType | None, str | None]:
    """Import OpenCV if possible.

    Returns
    -------
    tuple[ModuleType | None, str | None]
        The module, or ``None`` and the reason. OpenCV can be installed and
        still fail to import: the package with a GUI needs libGL, which small
        container images do not have.
    """
    try:
        return importlib.import_module("cv2"), None
    except ImportError as exc:
        return None, str(exc)


def _decode_with_opencv(data: bytes, reduction: int = 1) -> npt.NDArray[np.uint8] | None:
    """Decode a JPEG file with OpenCV.

    Parameters
    ----------
    data : bytes
        Content of the file.
    reduction : int
        How many times smaller to decode it: 1, 2, 4, or 8.

    Returns
    -------
    npt.NDArray[np.uint8] | None
        RGB pixels with the EXIF orientation applied, or ``None`` if OpenCV is
        missing or cannot read the file; Pillow then has the last word.
    """
    cv2, _ = _find_opencv()
    if cv2 is None:
        return None
    encoded = np.frombuffer(data, dtype=np.uint8)
    try:
        # Reduced images are only in BGR, and so are all of them in old versions.
        if reduction == 1 and hasattr(cv2, "IMREAD_COLOR_RGB"):
            return cv2.imdecode(encoded, cv2.IMREAD_COLOR_RGB)
        flag = cv2.IMREAD_COLOR if reduction == 1 else getattr(cv2, f"IMREAD_REDUCED_COLOR_{reduction}")
        pixels = cv2.imdecode(encoded, flag)
        return None if pixels is None else cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
    except cv2.error:
        return None


# An RGB image: arrays inside the model, files or base64 on the wire.
Image = Annotated[npt.NDArray[np.uint8], ImageDecoder()]


@dataclass(frozen=True, slots=True)
class DecodedFile:
    """An image together with the file it came from.

    For a model that sends the image on: writing a file again takes longer
    than reading it, and JPEG would lose quality.

    Attributes
    ----------
    pixels : npt.NDArray[np.uint8]
        RGB array, the same as for :data:`Image`.
    data : bytes | None
        Content of the file, or ``None`` if the engine was given an array.
    """

    pixels: npt.NDArray[np.uint8]
    data: bytes | None

    def crop(self, box: Sequence[float]) -> "Crop":
        """Mark a part of the image to send to another model.

        Nothing is cut or copied yet, so it is cheap to call on the event loop.

        Parameters
        ----------
        box : Sequence[float]
            ``x1, y1, x2, y2`` in pixels, such as the ``box`` of a detection.
            Fractions are rounded outwards, and what lies outside of the image
            is left out.

        Returns
        -------
        Crop
            An input for a model from :mod:`anybatch.remote`.

        Raises
        ------
        ValueError
            If the box does not touch the image.
        """  # noqa: DOC502  (raised by snap_box)
        return Crop(self, snap_box(box, self.pixels.shape[0], self.pixels.shape[1]))


@dataclass(frozen=True, slots=True, eq=False)
class Crop:
    """A part of an image that is not cut out yet; made by ``photo.crop(box)``.

    Attributes
    ----------
    photo : DecodedFile
        The whole image.
    box : tuple[int, int, int, int]
        ``x1, y1, x2, y2`` in its pixels, without the last column and row.
    """

    photo: DecodedFile
    box: tuple[int, int, int, int]

    @property
    def pixels(self) -> npt.NDArray[np.uint8]:
        """The part as an RGB array of its own, copied on each access."""
        return cut(self.photo.pixels, self.box)

    @property
    def area(self) -> int:
        """Number of its pixels."""
        return box_area(self.box)


@dataclass(frozen=True, slots=True)
class Regions:
    """Parts of one image, each handled as an input of its own.

    A raw input: the image is decoded once for all of them.

    Attributes
    ----------
    image : object
        The image as a client sent it.
    boxes : Sequence[Sequence[float]]
        ``x1, y1, x2, y2`` of each part.
    """

    image: object
    boxes: Sequence[Sequence[float]]


def snap_box(box: Sequence[float], height: int, width: int) -> tuple[int, int, int, int]:
    """Round a box to whole pixels, outwards, and clip it to an image.

    Parameters
    ----------
    box : Sequence[float]
        ``x1, y1, x2, y2``.
    height : int
        Height of the image.
    width : int
        Its width.

    Returns
    -------
    tuple[int, int, int, int]
        A box of at least one pixel.

    Raises
    ------
    ValueError
        If it is not a box, or lies outside of the image.

    Examples
    --------
    >>> snap_box([-3, 0.2, 10.5, 4], height=100, width=200)
    (0, 0, 11, 4)
    """
    left, top, right, bottom = map(float, box)
    if not (left <= right and top <= bottom and all(map(math.isfinite, (left, top, right, bottom)))):
        raise ValueError("A box must be x1, y1, x2, y2 with x1 <= x2 and y1 <= y2.")
    if right < 0 or bottom < 0 or left >= width or top >= height:
        raise ValueError(f"The box lies outside of the image, which has {width} x {height} pixels.")
    x1, y1 = max(0, math.floor(left)), max(0, math.floor(top))
    # A box without an area, as a detector may return at an edge, gets one pixel.
    return x1, y1, min(width, max(math.ceil(right), x1 + 1)), min(height, max(math.ceil(bottom), y1 + 1))


def box_area(box: tuple[int, int, int, int]) -> int:
    """Count the pixels of a box.

    Parameters
    ----------
    box : tuple[int, int, int, int]
        From :func:`snap_box`.

    Returns
    -------
    int
        Their number.
    """
    return (box[2] - box[0]) * (box[3] - box[1])


def cut(pixels: npt.NDArray[np.uint8], box: tuple[int, int, int, int]) -> npt.NDArray[np.uint8]:
    """Copy a part of an image.

    Parameters
    ----------
    pixels : npt.NDArray[np.uint8]
        The image.
    box : tuple[int, int, int, int]
        From :func:`snap_box`.

    Returns
    -------
    npt.NDArray[np.uint8]
        A copy: a model may write into its input, and parts may overlap.
    """
    left, top, right, bottom = box
    return pixels[top:bottom, left:right].copy()


@dataclass(frozen=True, slots=True)
class ImageFileDecoder(ImageDecoder):
    """Decodes an image and keeps its file."""

    @override
    def decode(self, raw: object) -> object:
        """Decode an image file.

        Parameters
        ----------
        raw : object
            File content as ``bytes``, a base64 string, or an RGB array.

        Returns
        -------
        object
            A :class:`DecodedFile`.
        """
        data = None if isinstance(raw, np.ndarray) else raw if isinstance(raw, bytes) else _decode_base64(raw)
        pixels = ImageDecoder.decode(self, raw if data is None else data)
        return DecodedFile(cast(npt.NDArray[np.uint8], pixels), data)


# An image that keeps its file, for models that pass it on.
ImageFile = Annotated[DecodedFile, ImageFileDecoder()]


@dataclass(frozen=True, slots=True)
class InputFormat:
    """How the inputs of a model look in a request.

    Plain data, so that a process without the model can read requests too.

    Attributes
    ----------
    json_schema : Mapping[str, object]
        Schema of one input.
    list_depth : int
        Nesting of lists in one input: 0 for an image, 1 for a table row.
    object_depth : int
        The same for inputs that hold JSON objects. For a table row that may
        also be written as an object, it is 0 while `list_depth` is 1.
    takes_regions : bool
        Whether an input is an image, of which a client may ask for parts.
    """

    json_schema: Mapping[str, object]
    list_depth: int = 0
    object_depth: int = 0
    takes_regions: bool = False

    def split(self, value: object) -> list[object]:
        """Separate the ``input`` field of a request into single inputs.

        Parameters
        ----------
        value : object
            One input or a list of them. For a model whose input is itself a
            list, ``[1, 2]`` is one row and ``[[1, 2], [3, 4]]`` are two.

        Returns
        -------
        list[object]
            Inputs in order; empty if the client sent an empty list.
        """
        depth, inner = 0, value
        while isinstance(inner, list):
            depth += 1
            if not inner:
                break
            inner = inner[0]
        own_depth = self.object_depth if isinstance(inner, dict) else self.list_depth
        return list(value) if isinstance(value, list) and depth > own_depth else [value]


@dataclass(frozen=True, slots=True)
class InputParser:
    """How to read the inputs of one model.

    Attributes
    ----------
    parse : Callable[[object], object]
        Converts one raw input; raises :class:`InvalidInputError`.
    is_heavy : bool
        Whether to run `parse` in the CPU pool and bound its results.
    format : InputFormat
        How the inputs look before `parse`.
    prepare : Callable[[], None]
        Called once, before the first input.
    decode_whole : Callable[[object], object] | None
        For images: decodes one at its full size, to cut :class:`Regions` out
        of it. Each part then goes through `parse`. ``None`` for other inputs.
    """

    parse: Callable[[object], object]
    is_heavy: bool
    format: InputFormat
    prepare: Callable[[], None] = lambda: None
    decode_whole: Callable[[object], object] | None = None


def build_parser(input_type: object, *, least_scale: Callable[[int, int], float] | None = None) -> InputParser:
    """Choose how to read inputs of a type.

    Parameters
    ----------
    input_type : object
        ``Model.input_type``; may be an alias made with ``type``.
    least_scale : Callable[[int, int], float] | None
        For images; see :class:`ImageDecoder`.

    Returns
    -------
    InputParser
        Parser for that type.
    """
    resolved = resolve_alias(input_type)
    if get_origin(resolved) is Annotated:
        for mark in get_args(resolved)[1:]:
            if isinstance(mark, InputDecoder):
                if isinstance(mark, ImageDecoder) and least_scale is not None:
                    mark = replace(mark, least_scale=least_scale)
                return InputParser(
                    mark.decode,
                    is_heavy=True,
                    format=InputFormat(mark.json_schema(), takes_regions=isinstance(mark, ImageDecoder)),
                    prepare=mark.prepare,
                    # Never reduced: a part would lose the detail it is cut out for.
                    decode_whole=(
                        ImageDecoder(max_pixels=mark.max_pixels).decode if isinstance(mark, ImageDecoder) else None
                    ),
                )
    if resolved is object:
        return InputParser(lambda raw: raw, is_heavy=False, format=InputFormat({}))
    # TypeAdapter takes any type form; `type` is the closest a checker knows.
    type_form = cast(type[object], input_type)
    try:
        adapter: TypeAdapter[object] = TypeAdapter(type_form)
        schema: Mapping[str, object] = adapter.json_schema(ref_template="#/components/schemas/{model}")
    except PydanticSchemaGenerationError:
        # A class pydantic does not know, e.g. np.ndarray. Only Python callers
        # can pass one; for JSON the author would add an InputDecoder.
        adapter = TypeAdapter(type_form, config=ConfigDict(arbitrary_types_allowed=True))
        schema = {}

    def parse(raw: object) -> object:
        """Check one input with pydantic.

        Parameters
        ----------
        raw : object
            Value from JSON or from a Python caller.

        Returns
        -------
        object
            Converted value.

        Raises
        ------
        InvalidInputError
            If the value does not fit the type; does not quote the value.
        """
        try:
            return adapter.validate_python(raw)
        except ValidationError as exc:
            raise InvalidInputError(describe_problems(exc)) from exc

    return InputParser(
        parse,
        is_heavy=False,
        format=InputFormat(
            schema, list_depth=_list_depth(input_type), object_depth=_list_depth(input_type, of_objects=True)
        ),
    )


def describe_problems(error: ValidationError) -> str:
    """Explain a validation error without repeating the client's values.

    Parameters
    ----------
    error : ValidationError
        Error raised by pydantic.

    Returns
    -------
    str
        Fields and problems, e.g. ``"conf: Input should be a valid number"``.
    """
    problems = []
    for item in error.errors(include_input=False, include_url=False):
        location = ".".join(map(str, item["loc"]))
        problems.append(f"{location}: {item['msg']}" if location else item["msg"])
    return "; ".join(problems)


def _decode_base64(raw: object) -> bytes:
    """Read base64, optionally written as a ``data:`` URL.

    Parameters
    ----------
    raw : object
        JSON value sent by the client.

    Returns
    -------
    bytes
        Decoded content.

    Raises
    ------
    InvalidInputError
        If the value is not base64.
    """
    if not isinstance(raw, str):
        raise InvalidInputError("Expected a base64 string.")
    if raw.startswith(("http://", "https://")):
        raise InvalidInputError("URLs are not supported; send base64 or upload the file as multipart/form-data.")
    encoded = raw.partition(",")[2] if raw.startswith("data:") else raw
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidInputError("The input is not valid base64.") from exc


def _list_depth(input_type: object, *, of_objects: bool = False) -> int:
    """Count the nested lists at the start of a type.

    Parameters
    ----------
    input_type : object
        Type such as ``list[list[float]]``.
    of_objects : bool
        For a union, look at the variants that hold JSON objects rather than
        at the ones that do not.

    Returns
    -------
    int
        ``2`` for the example, ``0`` for anything that is not a list.
    """
    input_type = resolve_alias(input_type)
    origin, arguments = get_origin(input_type) or input_type, get_args(input_type)
    if origin in (Union, UnionType):
        wanted = [variant for variant in arguments if _holds_objects(variant) == of_objects]
        return max(_list_depth(variant, of_objects=of_objects) for variant in wanted or arguments)
    if origin not in (list, tuple, Sequence):
        return 0
    return 1 + (_list_depth(arguments[0], of_objects=of_objects) if arguments else 0)


def _holds_objects(input_type: object) -> bool:
    """Tell whether a type is a JSON object, or a list of them.

    Parameters
    ----------
    input_type : object
        One variant of a union.

    Returns
    -------
    bool
        Whether its innermost element is an object.
    """
    input_type = resolve_alias(input_type)
    origin, arguments = get_origin(input_type) or input_type, get_args(input_type)
    if origin in (list, tuple, Sequence):
        return bool(arguments) and _holds_objects(arguments[0])
    if not isinstance(origin, type):
        return False
    return issubclass(origin, Mapping | BaseModel) or is_typeddict(origin) or is_dataclass(origin)
