"""Any model in the ONNX format, on ONNX Runtime.

::

    model.onnx ──> exported by ultralytics? ── yes ──> preset yolo: /v1/detect, /v1/segment, /v1/classify
                                            └─ no ───> tensors in, tensors out: /v1/predict

For other models, one input of a request is one item without the batch axis: a
nested list for a model with one input, or an object with the inputs by name.
Preprocessing is up to the client, since an ONNX file does not describe it.
"""

from collections.abc import Mapping
from typing import TypedDict, cast, override

import numpy as np
import numpy.typing as npt
from pydantic import ConfigDict

from anybatch.errors import InvalidInputError
from anybatch.model import Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.onnx_session import OnnxInput, OnnxSession, with_batch_limit

type _Item = tuple[npt.NDArray[np.generic], ...]


def _shapes(item: _Item) -> tuple[tuple[int, ...], ...]:
    """Group items that fit into one batch.

    Parameters
    ----------
    item : _Item
        Arrays of one item.

    Returns
    -------
    tuple[tuple[int, ...], ...]
        Their shapes.
    """
    return tuple(array.shape for array in item)


class OnnxPredictor(Model[object, Params]):
    """Runs a model on numbers and returns its raw outputs.

    Create it with :func:`create`, which also sets ``input_type`` to match the
    inputs of the file.

    Parameters
    ----------
    session : OnnxSession
        Opened model.
    """

    task = "predict"

    def __init__(self, session: OnnxSession) -> None:
        self._session: OnnxSession = session

    @override
    def load(self) -> None:
        """Run the model once, and make sure that its outputs can be split.

        A file does not say which axis of an output belongs to the batch. A
        detector that returns the boxes of all images in one list would hand
        them to the wrong requests, so such models are refused here.

        Raises
        ------
        PresetError
            If an output does not have one element per item.
        """
        self._session.warn_if_slow()
        if any(size is None for spec in self._session.inputs for size in spec.shape):
            # Not every size suits every model, so there is nothing safe to try.
            return
        blank = tuple(_blank(spec) for spec in self._session.inputs)
        for count in (1,) if self._session.max_batch_size == 1 else (2, 3):
            try:
                _ = self.forward.direct([blank] * count)
            except ValueError as exc:
                raise PresetError(f"The outputs cannot be split between requests. {exc}") from exc

    @batched(max_batch_size=32, max_wait_ms=5, key=_shapes)
    def forward(self, batch: list[_Item]) -> list[dict[str, object]]:
        """Run a batch of items with equal shapes.

        Parameters
        ----------
        batch : list[_Item]
            For each item, its arrays in the order of the model's inputs.

        Returns
        -------
        list[dict[str, object]]
            Outputs of each item by name.
        """
        outputs = self._session.run([np.stack(arrays) for arrays in zip(*batch, strict=True)])
        return [{name: rows[index] for name, rows in outputs.items()} for index in range(len(batch))]

    @override
    async def run(self, item: object, params: Params) -> dict[str, object]:
        """Run the model on one item.

        Parameters
        ----------
        item : object
            Nested list, or an object with the inputs by name.
        params : Params
            None are supported.

        Returns
        -------
        dict[str, object]
            Under ``output``, the only output of the model, or an object with
            all of them by name.
        """
        specs = self._session.inputs
        values = [item] if len(specs) == 1 else [cast(Mapping[str, object], item)[spec.name] for spec in specs]
        # Converting an image written as JSON takes milliseconds.
        arrays = await self.offload(
            lambda: tuple(_to_array(value, spec) for value, spec in zip(values, specs, strict=True))
        )
        outputs = await self.forward(arrays)
        return {"output": next(iter(outputs.values())) if len(outputs) == 1 else outputs}


def create(weights: str, *, device: str = "auto", imgsz: int | None = None) -> Model[object]:
    """Open the file and create the model that fits it.

    Parameters
    ----------
    weights : str
        Path of an ``.onnx`` file.
    device : str
        ``"cpu"``, ``"cuda"``, or ``"cuda:1"``; ``"auto"`` takes a GPU if ONNX
        Runtime can use one.
    imgsz : int | None
        For YOLO exported with dynamic sizes: longer side of the image given
        to the network. By default the size it was exported with.

    Returns
    -------
    Model[object]
        Model of the preset ``yolo`` for a file exported by ultralytics, else
        an :class:`OnnxPredictor`.

    Raises
    ------
    PresetError
        If the file cannot be served, or `imgsz` does not apply to it.
    """
    session = OnnxSession(weights, device)
    if {"task", "stride", "names"} <= session.metadata.keys():
        try:
            from anybatch.presets.yolo import create_from_onnx
        except ModuleNotFoundError as exc:
            raise PresetError(
                f"{weights} is a YOLO model and needs {exc.name}; run: pip install 'anybatch[onnx,yolo]'"
            ) from exc
        return cast(Model[object], create_from_onnx(session, imgsz=imgsz))
    if imgsz is not None:
        raise PresetError("--imgsz is for YOLO; this model takes arrays of numbers.")
    cls = with_batch_limit(OnnxPredictor, session.max_batch_size)
    # The server checks inputs and documents them by this attribute.
    typed = cast(type[OnnxPredictor], type(cls.__name__, (cls,), {"input_type": _input_type(session.inputs)}))
    return typed(session)


def _input_type(specs: list[OnnxInput]) -> object:
    """Describe one item as a Python type.

    Parameters
    ----------
    specs : list[OnnxInput]
        Inputs of the model.

    Returns
    -------
    object
        For example ``list[list[float]]``; for several inputs, a ``TypedDict``
        that rejects unknown names.
    """
    types: dict[str, object] = {}
    for spec in specs:
        nested: object = _element_type(spec.dtype)
        for _ in spec.shape:
            nested = list[nested]
        types[spec.name] = nested
    if len(specs) == 1:
        return types[specs[0].name]
    # Input names may be anything, "input.1" included, so there is no class to
    # write; TypedDict is also the only such type that takes any key.
    inputs = TypedDict("Inputs", types)  # pyright: ignore[reportArgumentType, reportGeneralTypeIssues]
    setattr(inputs, "__pydantic_config__", ConfigDict(extra="forbid"))  # noqa: B010
    return inputs


def _element_type(dtype: type[np.generic]) -> type:
    """Choose the JSON type for an element type.

    Parameters
    ----------
    dtype : type[np.generic]
        Element type of an input.

    Returns
    -------
    type
        ``bool``, ``int``, ``float``, or ``str``.
    """
    if issubclass(dtype, np.bool_):
        return bool
    if issubclass(dtype, np.integer):
        return int
    return float if issubclass(dtype, np.floating) else str


def _to_array(value: object, spec: OnnxInput) -> npt.NDArray[np.generic]:
    """Convert one input of an item, before it can spoil a batch.

    Parameters
    ----------
    value : object
        Nested list, already of the right depth and element type.
    spec : OnnxInput
        What the model expects.

    Returns
    -------
    npt.NDArray[np.generic]
        Array without the batch axis.

    Raises
    ------
    InvalidInputError
        If the lists are uneven, the sizes are wrong, or a number does not fit
        the type.
    """
    try:
        array = np.asarray(value, dtype=spec.dtype)
    except (ValueError, OverflowError) as exc:
        raise InvalidInputError(
            f"{spec.name}: lists of one level must have equal lengths, and numbers must fit {spec.dtype.__name__}."
        ) from exc
    # Uneven lists of strings do not raise: they become an array of lists.
    fits = array.ndim == len(spec.shape) and all(
        expected in (None, size) for expected, size in zip(spec.shape, array.shape, strict=True)
    )
    if not fits:
        expected = ", ".join("any" if size is None else str(size) for size in spec.shape)
        raise InvalidInputError(f"{spec.name}: expected the shape [{expected}], got {list(array.shape)}.")
    return array


def _blank(spec: OnnxInput) -> npt.NDArray[np.generic]:
    """Make an item for a trial run.

    Parameters
    ----------
    spec : OnnxInput
        Input whose sizes are all fixed.

    Returns
    -------
    npt.NDArray[np.generic]
        Zeros, or empty strings.
    """
    shape = tuple(size or 0 for size in spec.shape)
    return np.full(shape, "", dtype=object) if spec.dtype is np.object_ else np.zeros(shape, dtype=spec.dtype)
