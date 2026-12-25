"""Read a request body: JSON, or files uploaded as multipart/form-data.

Both forms carry the same things. In JSON, ``model``, ``input``, and
``background`` sit next to the model's own parameters; in a form, the inputs
are the files named ``file`` and every other field is a parameter.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass

from pydantic_core import from_json
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException
from starlette.requests import Request

from anybatch.errors import InvalidInputError
from anybatch.inputs import InputFormat

# Names the server reads itself; a model cannot use them for parameters.
RESERVED_FIELDS = frozenset({"model", "input", "file", "background"})
# A form can only carry text.
_FLAGS: Mapping[object, bool] = {True: True, False: False, "true": True, "false": False}


@dataclass(frozen=True, slots=True)
class InferenceRequest:
    """A request body, not yet checked against the model.

    Attributes
    ----------
    model : str | None
        Model the client asked for, if it named one.
    inputs : list[object]
        Raw inputs; at least one.
    params : Mapping[str, object]
        Everything else in the body.
    is_background : bool
        Whether the client wants an id now and the result later.
    """

    model: str | None
    inputs: list[object]
    params: Mapping[str, object]
    is_background: bool = False


async def read_request(request: Request, input_format: InputFormat) -> InferenceRequest:
    """Read the body in whichever format the client chose.

    Parameters
    ----------
    request : Request
        Incoming request.
    input_format : InputFormat
        Decides whether a list is one input or several.

    Returns
    -------
    InferenceRequest
        The parts of the body.

    Raises
    ------
    InvalidInputError
        If the body is malformed or has no input.
    """
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        model, inputs, params = await _read_form(request)
    else:
        model, inputs, params = await _read_json(request, input_format)
    if model is not None and not isinstance(model, str):
        raise InvalidInputError("model must be a string.")
    if not inputs:
        raise InvalidInputError("The request has no input.")
    background = params.pop("background", False)
    # The type check keeps out 1 and 0, which are equal to True and False, and
    # lists, which cannot be looked up.
    if not isinstance(background, bool | str) or background not in _FLAGS:
        raise InvalidInputError("background must be true or false.")
    return InferenceRequest(model=model, inputs=inputs, params=params, is_background=_FLAGS[background])


async def _read_json(request: Request, input_format: InputFormat) -> tuple[object, list[object], dict[str, object]]:
    """Read a JSON body.

    Parameters
    ----------
    request : Request
        Incoming request.
    input_format : InputFormat
        Splits the ``input`` field.

    Returns
    -------
    tuple[object, list[object], dict[str, object]]
        Model, inputs, and parameters.

    Raises
    ------
    InvalidInputError
        If the body is not a JSON object with an ``input``.
    """
    try:
        body: object = from_json(await request.body())
    except ValueError as exc:
        raise InvalidInputError("The body is not valid JSON; for files use multipart/form-data.") from exc
    if not isinstance(body, dict) or "input" not in body:
        raise InvalidInputError('The body must be a JSON object with an "input" field.')
    inputs = input_format.split(body.pop("input"))
    return body.pop("model", None), inputs, body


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
        async with request.form() as form:
            for name, value in form.multi_items():
                if isinstance(value, UploadFile):
                    if name != "file":
                        raise InvalidInputError(f"Upload files in the field 'file', not {name!r}.")
                    inputs.append(await value.read())
                else:
                    fields.setdefault(name, []).append(value if name == "model" else _parse_field(value))
    except MultiPartException as exc:
        raise InvalidInputError(f"The form is malformed: {exc.message}") from exc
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
            return json.loads(value)
        except ValueError:
            return value
    return value
