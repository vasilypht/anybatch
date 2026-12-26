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
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, is_dataclass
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
    """

    max_pixels: int = 50_000_000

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
                pixels = image.width * image.height
                if pixels > self.max_pixels:
                    raise InvalidInputError(f"The image has {pixels} pixels; the limit is {self.max_pixels}.")
                if image.format == "JPEG" and image.mode in ("RGB", "L") and data.endswith(_JPEG_END):
                    # Without the end marker the file is cut off, and some
                    # versions of OpenCV would fill the rest with gray.
                    decoded = _decode_with_opencv(data)
                    if decoded is not None:
                        return decoded
                # exif_transpose() and convert() copy the image even when
                # there is nothing to change.
                is_turned = image.getexif().get(_EXIF_ORIENTATION, 1) != 1
                upright = ImageOps.exif_transpose(image) if is_turned else image
                if upright.mode.startswith("I"):
                    # 16-bit grayscale: convert("RGB") would clip instead of scaling.
                    gray = (np.asarray(upright).astype(np.uint32) >> 8).astype(np.uint8)
                    return np.repeat(gray[:, :, None], 3, axis=2)
                return np.array(upright if upright.mode == "RGB" else upright.convert("RGB"))
        except InvalidInputError:
            raise
        except Exception as exc:
            # Pillow raises many unrelated types on damaged files.
            raise InvalidInputError("The input is not a readable image.") from exc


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


def _decode_with_opencv(data: bytes) -> npt.NDArray[np.uint8] | None:
    """Decode a JPEG file with OpenCV.

    Parameters
    ----------
    data : bytes
        Content of the file.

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
        # Old versions have only BGR.
        if hasattr(cv2, "IMREAD_COLOR_RGB"):
            return cv2.imdecode(encoded, cv2.IMREAD_COLOR_RGB)
        pixels = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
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
    """

    json_schema: Mapping[str, object]
    list_depth: int = 0
    object_depth: int = 0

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
    """

    parse: Callable[[object], object]
    is_heavy: bool
    format: InputFormat
    prepare: Callable[[], None] = lambda: None


def build_parser(input_type: object) -> InputParser:
    """Choose how to read inputs of a type.

    Parameters
    ----------
    input_type : object
        ``Model.input_type``; may be an alias made with ``type``.

    Returns
    -------
    InputParser
        Parser for that type.
    """
    resolved = resolve_alias(input_type)
    if get_origin(resolved) is Annotated:
        for mark in get_args(resolved)[1:]:
            if isinstance(mark, InputDecoder):
                return InputParser(
                    mark.decode,
                    is_heavy=True,
                    format=InputFormat(mark.json_schema()),
                    prepare=mark.prepare,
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
