"""Results of a model as JSON: the entries of the ``data`` list."""

from collections.abc import Callable, Mapping
from dataclasses import is_dataclass

from pydantic import BaseModel
from pydantic_core import to_json

# "object" of each entry in "data"; a task that is not here uses its own name.
_OBJECT_NAMES = {
    "detect": "detection",
    "segment": "segmentation",
    "classify": "classification",
    "predict": "prediction",
    "embeddings": "embedding",
}


def data_entry(index: int, task: str, output: object) -> dict[str, object]:
    """Wrap one output of the model for the ``data`` list.

    Parameters
    ----------
    index : int
        Position of the input in the request.
    task : str
        Task of the model.
    output : object
        What ``Model.run`` returned.

    Returns
    -------
    dict[str, object]
        Fields of a dict, dataclass, or pydantic model side by side with
        ``index`` and ``object``; any other value under ``output``.
    """
    if isinstance(output, BaseModel):
        fields: Mapping[str, object] = output.model_dump()
    elif is_dataclass(output) and not isinstance(output, type):
        fields = {name: getattr(output, name) for name in output.__dataclass_fields__}
    elif isinstance(output, Mapping):
        fields = output
    else:
        fields = {"output": output}
    head = entry_head(index, task)
    return {**head, **fields, **head}


def entry_head(index: int, task: str) -> dict[str, object]:
    """Build the fields every entry of ``data`` has.

    Parameters
    ----------
    index : int
        Position of the input in the request.
    task : str
        Task of the model.

    Returns
    -------
    dict[str, object]
        ``index`` and ``object``.
    """
    return {"index": index, "object": _OBJECT_NAMES.get(task, task)}


def encode_json(value: object) -> bytes:
    """Serialize a value, NumPy arrays and scalars included.

    Parameters
    ----------
    value : object
        Data to send.

    Returns
    -------
    bytes
        JSON; NaN and infinity become ``null``.
    """
    return to_json(value, fallback=_to_plain, inf_nan_mode="null")


def _to_plain(value: object) -> object:
    """Convert a value that JSON does not know.

    Parameters
    ----------
    value : object
        NumPy array or scalar, or a tensor of any framework.

    Returns
    -------
    object
        Lists and numbers.

    Raises
    ------
    TypeError
        If the value has no ``tolist`` method.
    """
    to_list: Callable[[], object] | None = getattr(value, "tolist", None)
    if to_list is None:
        raise TypeError(f"Cannot send a {type(value).__name__} as JSON; return dicts, lists, numbers, or arrays.")
    return to_list()
