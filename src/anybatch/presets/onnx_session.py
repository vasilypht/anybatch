"""Opening ONNX files and running batches through ONNX Runtime.

Shared by the presets that serve ``.onnx`` files, and free of PyTorch.
"""

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import structlog

from anybatch.model import Model, batched
from anybatch.presets import PresetError

_logger = structlog.get_logger(__name__)

_CUDA = "CUDAExecutionProvider"
_CPU = "CPUExecutionProvider"

# How ONNX Runtime names element types, for the types JSON and NumPy can hold.
_DTYPES: dict[str, type[np.generic]] = {
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(int8)": np.int8,
    "tensor(int16)": np.int16,
    "tensor(int32)": np.int32,
    "tensor(int64)": np.int64,
    "tensor(uint8)": np.uint8,
    "tensor(uint16)": np.uint16,
    "tensor(uint32)": np.uint32,
    "tensor(uint64)": np.uint64,
    "tensor(bool)": np.bool_,
    "tensor(string)": np.object_,
}


@dataclass(frozen=True, slots=True)
class OnnxInput:
    """One input of an ONNX model.

    Attributes
    ----------
    name : str
        Name in the graph.
    dtype : type[np.generic]
        Element type; ``np.object_`` for strings.
    shape : tuple[int | None, ...]
        Shape of one item, without the batch axis. ``None`` is a size that
        may differ between runs.
    """

    name: str
    dtype: type[np.generic]
    shape: tuple[int | None, ...]


class OnnxSession:
    """An ONNX model whose inputs and outputs all start with the batch axis.

    Parameters
    ----------
    weights : str
        Path of an ``.onnx`` file.
    device : str
        ``"cpu"``, ``"cuda"``, ``"cuda:1"``, or ``"auto"`` for the first GPU,
        or the CPU without one.

    Attributes
    ----------
    inputs : list[OnnxInput]
        Inputs of the graph.
    metadata : Mapping[str, str]
        Text the exporter stored in the file.
    max_batch_size : int | None
        Most items the model can take at once: 1 if it was exported for
        exactly one, ``None`` if any number fits. Lower it if the metadata
        tells of a limit that the shapes do not show.

    Raises
    ------
    PresetError
        If the file is missing or unreadable, the device is not available, or
        items cannot be batched along the first axis.
    """

    def __init__(self, weights: str, device: str = "auto") -> None:
        if not Path(weights).is_file():
            raise PresetError(f"There is no file {weights}.")
        self._session: ort.InferenceSession = _open(weights, device)
        self._device: str = device
        self.metadata: Mapping[str, str] = dict(self._session.get_modelmeta().custom_metadata_map)
        nodes = self._session.get_inputs()
        self.inputs: list[OnnxInput] = [_describe_input(node) for node in nodes]
        sizes = {node.shape[0] for node in nodes if isinstance(node.shape[0], int)}
        if sizes - {1}:
            raise PresetError(
                f"{weights} was exported for batches of exactly {max(sizes)}; export it with a dynamic batch axis."
            )
        self.max_batch_size: int | None = 1 if sizes else None
        self._output_names: list[str] = [node.name for node in self._session.get_outputs()]

    def warn_if_slow(self) -> None:
        """Log what keeps the model slow: no batching, or no GPU.

        Call it from ``Model.load``. The file is opened earlier, when the
        server has not set up its JSON log yet.
        """
        warn_if_gpu_lost(self._session, self._device)
        if self.max_batch_size == 1:
            _logger.warning(
                "onnx_batching_disabled",
                reason="the model was exported with a batch size of 1",
                hint="export it with a dynamic batch axis; for YOLO: yolo export format=onnx dynamic=True, plus batch=16 with nms=True",
            )

    def run(self, inputs: Sequence[npt.NDArray[np.generic]]) -> dict[str, Sequence[object]]:
        """Run a batch.

        Parameters
        ----------
        inputs : Sequence[npt.NDArray[np.generic]]
            One array for each of :attr:`inputs`, batch axis first. Converted
            to the types the model expects.

        Returns
        -------
        dict[str, Sequence[object]]
            Outputs by name, each with one element per item: an array, or a
            list of dicts from classifiers converted by skl2onnx.

        Raises
        ------
        ValueError
            If an output does not have one element per item.
        """
        feeds = {
            spec.name: array.astype(spec.dtype, copy=False) for spec, array in zip(self.inputs, inputs, strict=True)
        }
        count = len(inputs[0])
        limit = self.max_batch_size or count
        if count > limit:
            # Only when the operator raises --max-batch-size over the limit.
            parts = [
                self._session.run(None, {name: array[start : start + limit] for name, array in feeds.items()})
                for start in range(0, count, limit)
            ]
            outputs = [[row for output in group for row in _rows(output)] for group in zip(*parts, strict=True)]
        else:
            outputs = [_rows(output) for output in self._session.run(None, feeds)]
        for name, output in zip(self._output_names, outputs, strict=True):
            if len(output) != count:
                raise ValueError(f"Output {name!r} has {len(output)} elements for a batch of {count}.")
        return dict(zip(self._output_names, outputs, strict=True))


# Any, because Model is invariant: a model of images is not a Model[object].
def with_batch_limit[ModelT: Model[Any, Any]](cls: type[ModelT], limit: int | None) -> type[ModelT]:
    """Lower the batch size of the ``forward`` stage to what the file allows.

    Running a larger batch in parts would make its first request wait for the
    last one.

    Parameters
    ----------
    cls : type[ModelT]
        Model with a batched ``forward``.
    limit : int | None
        Most items per batch. With 1, items do not wait for others either.

    Returns
    -------
    type[ModelT]
        `cls` itself if its batches fit, else a subclass with the same name,
        which logs and errors show.
    """
    stage = cls.stages()["forward"]
    if limit is None or limit >= stage.config.max_batch_size:
        return cls

    def any_key(item: object) -> Hashable:
        """Group items as the original stage does.

        Parameters
        ----------
        item : object
            Item of a batch.

        Returns
        -------
        Hashable
            Its key.
        """
        return None if stage.key is None else stage.key(item)

    @batched(max_batch_size=limit, max_wait_ms=0 if limit == 1 else stage.config.max_wait_ms, key=any_key)
    def forward(self: ModelT, batch: list[object]) -> list[object]:
        """Run the original stage.

        Parameters
        ----------
        self : ModelT
            The model.
        batch : list[object]
            Items.

        Returns
        -------
        list[object]
            Their outputs.
        """
        return stage.__get__(self, cls).direct(batch)

    return cast(type[ModelT], type(cls.__name__, (cls,), {"forward": forward, "__doc__": cls.__doc__}))


def _open(weights: str, device: str) -> ort.InferenceSession:
    """Create a session on the requested device.

    Parameters
    ----------
    weights : str
        Path of the file.
    device : str
        Device option; see :class:`OnnxSession`.

    Returns
    -------
    ort.InferenceSession
        Session, certain to run where it was asked to.

    Raises
    ------
    PresetError
        If the file cannot be read, or a GPU was requested by name and cannot
        be used. ONNX Runtime itself would silently continue on the CPU.
    """
    gpu = pick_gpu(device)
    providers: list[str | tuple[str, dict[str, object]]] = [_CPU]
    if gpu is not None:
        providers.insert(0, (_CUDA, {"device_id": gpu}))
    try:
        session = ort.InferenceSession(weights, providers=providers)
    except Exception as exc:
        # ONNX Runtime raises a separate, unrelated class for every status.
        raise PresetError(f"ONNX Runtime cannot load {weights}: {exc}") from exc
    check_gpu(session, device)
    return session


def pick_gpu(device: str) -> int | None:
    """Read a device option for ONNX Runtime.

    Parameters
    ----------
    device : str
        ``"cpu"``, ``"cuda"``, ``"cuda:1"``, or ``"auto"``.

    Returns
    -------
    int | None
        Number of the GPU, or ``None`` for the CPU.

    Raises
    ------
    PresetError
        If the option is malformed, or names a GPU that the installed ONNX
        Runtime cannot use.
    """
    kind, _, index = device.partition(":")
    if kind not in ("auto", "cpu", "cuda") or (index and not (kind == "cuda" and index.isdecimal())):
        raise PresetError(f"Unknown device {device!r}; use auto, cpu, cuda, or cuda:1.")
    has_cuda = _CUDA in ort.get_available_providers()
    if kind == "cuda" and not has_cuda:
        raise PresetError(
            f"Device {device!r} is not available: the installed ONNX Runtime has no CUDA support. "
            + "Replace the package onnxruntime with onnxruntime-gpu[cuda,cudnn]."
        )
    if kind == "cpu" or not has_cuda:
        return None
    # Finds the CUDA libraries that come with PyTorch or as pip packages.
    ort.preload_dlls()
    return int(index or 0)


def check_gpu(session: ort.InferenceSession, device: str) -> None:
    """Make sure a session runs on the GPU that was asked for.

    Parameters
    ----------
    session : ort.InferenceSession
        Open session.
    device : str
        Device option it was opened with.

    Raises
    ------
    PresetError
        If a GPU was requested by name but CUDA did not start. ONNX Runtime
        itself would silently continue on the CPU.
    """
    if device.startswith("cuda") and _CUDA not in session.get_providers():
        raise PresetError(f"ONNX Runtime could not start on {device!r}; its message above says why.")


def warn_if_gpu_lost(session: ort.InferenceSession, device: str) -> None:
    """Log that a model runs on the CPU although there should be a GPU.

    Parameters
    ----------
    session : ort.InferenceSession
        Open session.
    device : str
        Device option it was opened with.
    """
    if device == "auto" and _CUDA in ort.get_available_providers() and _CUDA not in session.get_providers():
        _logger.warning("onnx_gpu_not_used", hint="ONNX Runtime could not start CUDA; the model runs on the CPU")


def _describe_input(node: ort.NodeArg) -> OnnxInput:
    """Read the type and shape of an input.

    Parameters
    ----------
    node : ort.NodeArg
        Input of the graph.

    Returns
    -------
    OnnxInput
        Its description.

    Raises
    ------
    PresetError
        If it is not a tensor of a supported type with a batch axis.
    """
    if node.type not in _DTYPES:
        raise PresetError(f"Input {node.name!r} has the type {node.type}, which is not supported.")
    if not node.shape:
        raise PresetError(f"Input {node.name!r} is a single value without a batch axis, so requests cannot share it.")
    # A dynamic size is a name, or None if the exporter gave it no name.
    shape = tuple(size if isinstance(size, int) else None for size in node.shape[1:])
    return OnnxInput(node.name, _DTYPES[node.type], shape)


def _rows(output: object) -> Sequence[object]:
    """View an output as a sequence of items.

    Parameters
    ----------
    output : object
        Array, or a list for sequence outputs.

    Returns
    -------
    Sequence[object]
        The output itself; empty for a scalar, which has no batch axis.
    """
    return () if np.ndim(cast(npt.ArrayLike, output)) == 0 else cast(Sequence[object], output)
