"""Read a request body: JSON, or files uploaded as multipart/form-data.

Both forms carry the same things. In JSON, ``model``, ``input``, and
``background`` sit next to the model's own parameters; in a form, the inputs
are the files named ``file`` and every other field is a parameter.

For a model of images, ``regions`` are boxes in the only image. Each part is
then an input of its own, as if the client had cut it out.

A reranker also takes the body that other servers have settled on, with
``query`` and ``documents`` in place of ``input``.
"""

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from pydantic import TypeAdapter, ValidationError
from pydantic_core import from_json
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import Request

from anybatch.errors import InvalidInputError
from anybatch.inputs import InputFormat, Regions, describe_problems

# Names the server reads itself; a model cannot use them for parameters.
RESERVED_FIELDS = frozenset({"model", "input", "file", "background"})
# The same, for models that take images.
REGIONS_FIELD = "regions"
RERANK_TASK = "rerank"
_RERANK_FIELDS = ("query", "documents")
# A form can only carry text.
_FLAGS: Mapping[object, bool] = {True: True, False: False, "true": True, "false": False}

_BOXES: TypeAdapter[list[tuple[float, float, float, float]]] = TypeAdapter(list[tuple[float, float, float, float]])


class _MemoryParser(MultiPartParser):
    """Reads a form without temporary files.

    Starlette writes files over 1 MB to the disk, which made reading a photo of
    4 MB four times slower. They are read back into memory at once, and the
    server limits the size of a request, so the disk saves nothing.
    """

    spool_max_size = sys.maxsize
    # The name of the same setting in older versions.
    max_file_size = sys.maxsize


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    """A request body, not yet checked against the model.

    Attributes
    ----------
    model : str | None
        Model the client asked for, if it named one.
    inputs : Sequence[object]
        Raw inputs; at least one. With ``regions``, a single ``Regions``.
    params : Mapping[str, object]
        Everything else in the body.
    is_background : bool
        Whether the client wants an id now and the result later.
    is_bare : bool
        Whether the only input was written without ``input``, as Cohere and
        Jina do for rerankers. The answer then has no ``data`` either.
    """

    model: str | None
    inputs: Sequence[object]
    params: Mapping[str, object]
    is_background: bool = False
    is_bare: bool = False


async def read_request(request: Request, input_format: InputFormat, task: str) -> InferenceRequest:
    """Read the body in whichever format the client chose.

    Parameters
    ----------
    request : Request
        Incoming request.
    input_format : InputFormat
        Decides whether a list is one input or several.
    task : str
        Task of the model.

    Returns
    -------
    InferenceRequest
        The parts of the body.

    Raises
    ------
    InvalidInputError
        If the body is malformed or has no input.
    """
    is_bare = False
    if request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        model, inputs, params = await _read_form(request)
    else:
        body = await _read_json(request)
        is_bare = task == RERANK_TASK and "input" not in body and not body.keys().isdisjoint(_RERANK_FIELDS)
        if is_bare:
            body["input"] = {name: body.pop(name) for name in _RERANK_FIELDS if name in body}
        if "input" not in body:
            raise InvalidInputError('The body must be a JSON object with an "input" field.')
        inputs = input_format.split(body.pop("input"))
        model, params = body.pop("model", None), body
    if model is not None and not isinstance(model, str):
        raise InvalidInputError("model must be a string.")
    if not inputs:
        raise InvalidInputError("The request has no input.")
    background = params.pop("background", False)
    # The type check keeps out 1 and 0, which are equal to True and False, and
    # lists, which cannot be looked up.
    if not isinstance(background, bool | str) or background not in _FLAGS:
        raise InvalidInputError("background must be true or false.")
    if input_format.takes_regions and params.get(REGIONS_FIELD) is not None:
        if _FLAGS[background]:
            raise InvalidInputError("A background job cannot have regions.")
        inputs = [_read_regions(inputs, params[REGIONS_FIELD])]
    if input_format.takes_regions:
        _ = params.pop(REGIONS_FIELD, None)
    return InferenceRequest(
        model=model, inputs=inputs, params=params, is_background=_FLAGS[background], is_bare=is_bare
    )


def _read_regions(inputs: list[object], regions: object) -> Regions:
    """Check the field ``regions``.

    Parameters
    ----------
    inputs : list[object]
        Inputs of the request.
    regions : object
        Value of the field.

    Returns
    -------
    Regions
        The image with its boxes.

    Raises
    ------
    InvalidInputError
        If there are several images, or the value is not a list of boxes.
    """
    if len(inputs) != 1:
        raise InvalidInputError("A request with regions must have exactly one image.")
    try:
        boxes = _BOXES.validate_python(regions)
    except ValidationError as exc:
        raise InvalidInputError(f"regions must be a list of [x1, y1, x2, y2]: {describe_problems(exc)}") from exc
    if not boxes:
        raise InvalidInputError("regions must have at least one box; leave it out for the whole image.")
    return Regions(inputs[0], boxes)


async def _read_json(request: Request) -> dict[str, object]:
    """Read a JSON body.

    Parameters
    ----------
    request : Request
        Incoming request.

    Returns
    -------
    dict[str, object]
        The body.

    Raises
    ------
    InvalidInputError
        If the body is not a JSON object.
    """
    try:
        body: object = from_json(await request.body())
    except ValueError as exc:
        raise InvalidInputError("The body is not valid JSON; for files use multipart/form-data.") from exc
    if not isinstance(body, dict):
        raise InvalidInputError('The body must be a JSON object with an "input" field.')
    return body


async def _read_form(request: Request) -> tuple[object, list[object], dict[str, object]]:
    """Read uploaded files and form fields.

    Parameters
    ----------
    request : Request
        Incoming request.

    Returns
    -------
    tuple[object, list[object], dict[str, object]]
        Model, inputs, and parameters. A repeated field becomes a list, and a
        value that looks like a JSON array or object is parsed as one, since a
        form can only carry text.

    Raises
    ------
    InvalidInputError
        If the form is malformed or a file is not in the field ``file``.
    """
    inputs: list[object] = []
    fields: dict[str, list[object]] = {}
    try:
        form = await _MemoryParser(request.headers, request.stream()).parse()
    except MultiPartException as exc:
        raise InvalidInputError(f"The form is malformed: {exc.message}") from exc
    try:
        for name, value in form.multi_items():
            if isinstance(value, UploadFile):
                if name != "file":
                    raise InvalidInputError(f"Upload files in the field 'file', not {name!r}.")
                inputs.append(await value.read())
            else:
                fields.setdefault(name, []).append(value if name == "model" else _parse_field(value))
    finally:
        await form.close()
    params = {name: values[0] if len(values) == 1 else values for name, values in fields.items()}
    return params.pop("model", None), inputs, params


def _parse_field(value: str) -> object:
    """Read a form value that may hold a JSON array or object.

    Parameters
    ----------
    value : str
        Text of the field.

    Returns
    -------
    object
        Parsed JSON, or the text itself; numbers are left to pydantic.
    """
    if value.startswith(("[", "{")):
        try:
            # Unlike json.loads, it refuses values nested so deeply that they
            # could not be sent to the process of the engine.
            return from_json(value)
        except ValueError:
            return value
    return value
