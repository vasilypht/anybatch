"""Turn what a client sent into what a model takes.

The first type argument of a model says what one input is, and everything here
follows from it::

    Model[Image]         JPEG, PNG, ... as bytes or base64 -> RGB array
    Model[list[float]]   JSON checked by pydantic
    Model[str]           the same
    Model                anything, unchecked

A type of your own works like :data:`Image`: annotate it with an
:class:`InputDecoder`, ``Audio = Annotated[Waveform, AudioDecoder()]``.
"""

import base64
import binascii
import io
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, is_dataclass
from types import UnionType
from typing import Annotated, TypeAliasType, Union, cast, get_args, get_origin, is_typeddict, override

import numpy as np
import numpy.typing as npt
from PIL import Image as PilImage
from PIL import ImageOps
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic.errors import PydanticSchemaGenerationError

from anybatch.errors import InvalidInputError

# Pillow can open dozens of formats, some through external programs such as
# Ghostscript. Clients are not trusted, so only common raster formats are read.
_IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF")


class InputDecoder(ABC):
    """Converts a raw input that takes real CPU work to decode.

    Runs in the CPU pool, and the engine bounds how many decoded inputs exist
    at a time, so encoded inputs may queue without filling the memory.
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

    Attributes
    ----------
    max_pixels : int
        Larger images are rejected before decoding: a file of a few kilobytes
        can unpack to gigabytes.
    """

    max_pixels: int = 50_000_000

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
            with PilImage.open(io.BytesIO(data), formats=_IMAGE_FORMATS) as image:
                pixels = image.width * image.height
                if pixels > self.max_pixels:
                    raise InvalidInputError(f"The image has {pixels} pixels; the limit is {self.max_pixels}.")
                upright = ImageOps.exif_transpose(image)
                if upright.mode.startswith("I"):
                    # 16-bit grayscale: convert("RGB") would clip instead of scaling.
                    gray = (np.asarray(upright).astype(np.uint32) >> 8).astype(np.uint8)
                    return np.repeat(gray[:, :, None], 3, axis=2)
                return np.array(upright.convert("RGB"))
        except InvalidInputError:
            raise
        except Exception as exc:
            # Pillow raises many unrelated types on damaged files.
            raise InvalidInputError("The input is not a readable image.") from exc


# An RGB image: arrays inside the model, files or base64 on the wire.
Image = Annotated[npt.NDArray[np.uint8], ImageDecoder()]


@dataclass(frozen=True, slots=True)
class InputParser:
    """How to read the inputs of one model.

    Attributes
    ----------
    parse : Callable[[object], object]
        Converts one raw input; raises :class:`InvalidInputError`.
    is_heavy : bool
        Whether to run `parse` in the CPU pool and bound its results.
    list_depth : int
        Nesting of lists in one input: 0 for an image, 1 for a table row.
    object_depth : int
        The same for inputs that hold JSON objects. For a table row that may
        also be written as an object, it is 0 while `list_depth` is 1.
    json_schema : Mapping[str, object]
        Schema of one input.
    """

    parse: Callable[[object], object]
    is_heavy: bool
    list_depth: int
    object_depth: int
    json_schema: Mapping[str, object]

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


def build_parser(input_type: object) -> InputParser:
    """Choose how to read inputs of a type.

    Parameters
    ----------
    input_type : object
        First type argument of the model.

    Returns
    -------
    InputParser
        Parser for that type.
    """
    if get_origin(input_type) is Annotated:
        for mark in get_args(input_type)[1:]:
            if isinstance(mark, InputDecoder):
                return InputParser(
                    mark.decode, is_heavy=True, list_depth=0, object_depth=0, json_schema=mark.json_schema()
                )
    if input_type is object:
        return InputParser(lambda raw: raw, is_heavy=False, list_depth=0, object_depth=0, json_schema={})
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
        list_depth=_list_depth(input_type),
        object_depth=_list_depth(input_type, of_objects=True),
        json_schema=schema,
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
    while isinstance(input_type, TypeAliasType):
        input_type = input_type.__value__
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
    while isinstance(input_type, TypeAliasType):
        input_type = input_type.__value__
    origin, arguments = get_origin(input_type) or input_type, get_args(input_type)
    if origin in (list, tuple, Sequence):
        return bool(arguments) and _holds_objects(arguments[0])
    if not isinstance(origin, type):
        return False
    return issubclass(origin, Mapping | BaseModel) or is_typeddict(origin) or is_dataclass(origin)
