"""YOLO networks on TensorRT: the option ``--tensorrt`` for detection and segmentation.

TensorRT tries many ways to compute a network on the GPU it finds and writes the
fastest one into an *engine*. That takes about 20 seconds, so engines are kept on the
disk::

    network ──> ONNX ──> is there an engine for this file, GPU, and TensorRT? ──> load it
                (0.4 s)      └── no ──> build it (20 s) ──> save it ─────────────────┘

One engine serves all shapes of images and batches. On an RTX 5060 Ti, an engine for
one shape of images was only 2% to 10% faster than that, and photos have dozens of
shapes.

What the server does on the GPU after the network is a part of the engine, so it takes
``uint8`` pixels and returns rows of boxes. Everything after that is shared with
PyTorch.
"""

import hashlib
import importlib
import importlib.util
import io
import math
import os
import tempfile
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast, override

import structlog
import torch
from ultralytics.nn.modules import Detect
from ultralytics.nn.tasks import BaseModel

from anybatch.presets import PresetError
from anybatch.presets.yolo_graphs import Rows

_logger = structlog.get_logger(__name__)

# Larger batches run on PyTorch; the preset makes none by default.
_MAX_IMAGES = 16
# The batch for which TensorRT looks for the fastest way.
_USUAL_IMAGES = 8
_INPUT = "images"
_OUTPUTS = ("rows", "prototypes")
# As ultralytics exports for TensorRT.
_OPSET = 18


def check_installed() -> None:
    """Make sure that the packages for an engine are there.

    Raises
    ------
    PresetError
        If one is missing.
    """
    for package in ("tensorrt", "onnx"):
        if importlib.util.find_spec(package) is None:
            raise PresetError(f"--tensorrt needs the package {package}; run: pip install 'anybatch[yolo,tensorrt]'")


class _Exported(torch.nn.Module):
    """A network and what follows it, in the form that the exporter takes.

    Parameters
    ----------
    network : BaseModel
        Network. Registered here, so that the exporter finds its weights.
    compute : Callable[[torch.Tensor], Rows]
        Runs `network` and what follows it.
    """

    def __init__(self, network: BaseModel, compute: Callable[[torch.Tensor], Rows]) -> None:
        super().__init__()
        self.network: BaseModel = network
        self._compute: Callable[[torch.Tensor], Rows] = compute

    @override
    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Run the network.

        Parameters
        ----------
        pixels : torch.Tensor
            Batch of images.

        Returns
        -------
        tuple[torch.Tensor, ...]
            Boxes, and mask prototypes if the network has them.
        """
        return tuple(output for output in self._compute(pixels) if output is not None)


def export(network: BaseModel, compute: Callable[[torch.Tensor], Rows], side: int) -> bytes:
    """Write a network as ONNX for any number and shape of images.

    Parameters
    ----------
    network : BaseModel
        Network of ultralytics.
    compute : Callable[[torch.Tensor], Rows]
        Runs `network` and what follows it on ``uint8`` pixels, ``(images, 3,
        height, width)``.
    side : int
        Side of the images to trace it with.

    Returns
    -------
    bytes
        The file. The same network gives the same bytes in every process.
    """
    head = _head(network)
    parameter = next(network.parameters())
    pixels = torch.zeros((2, 3, side, side), dtype=torch.uint8, device=parameter.device)
    file = io.BytesIO()
    was_dynamic = head.dynamic
    # Otherwise the cells of this one shape would become constants of the file.
    head.dynamic = True
    try:
        with torch.inference_mode(), warnings.catch_warnings():
            # That this exporter is the old one, and that sizes in Python are traced
            # as constants, which the tests with other shapes rule out.
            warnings.simplefilter("ignore")
            outputs = _OUTPUTS[: sum(output is not None for output in compute(pixels))]
            sizes = {_INPUT: {0: "images", 2: "height", 3: "width"}, "rows": {0: "images", 1: "boxes"}}
            if len(outputs) > 1:
                sizes[_OUTPUTS[1]] = {0: "images", 2: "mask_height", 3: "mask_width"}
            _ = torch.onnx.export(
                _Exported(network, compute).eval(),
                (pixels,),
                # The old exporter also takes a file object, unlike the new one, whose types these are.
                cast(Any, file),
                opset_version=_OPSET,
                input_names=[_INPUT],
                output_names=list(outputs),
                dynamic_axes=sizes,
                dynamo=False,
            )
    finally:
        head.dynamic = was_dynamic
    return file.getvalue()


class YoloEngine:
    """A TensorRT engine of a network.

    Parameters
    ----------
    network : BaseModel
        Network of ultralytics on an NVIDIA GPU.
    compute : Callable[[torch.Tensor], Rows]
        Runs `network` and what follows it on ``uint8`` pixels, ``(images, 3,
        height, width)``.
    device : torch.device
        Where the network is.
    largest : int
        Longest side of an image.
    """

    def __init__(
        self, network: BaseModel, compute: Callable[[torch.Tensor], Rows], device: torch.device, largest: int
    ) -> None:
        self._network: BaseModel = network
        self._compute: Callable[[torch.Tensor], Rows] = compute
        self._device: torch.device = device
        self._stride: int = max(32, int(cast(torch.Tensor, network.stride).max()))
        self._largest: int = math.ceil(largest / self._stride) * self._stride
        self._smallest: int = _smallest_side(network, self._stride)
        self._shape: tuple[int, ...] | None = None
        self._output_shapes: list[tuple[int, ...]] = []

    def prepare(self, name: str, folder: Path | None = None) -> None:
        """Load the engine from the disk, or build it and save it there.

        Parameters
        ----------
        name : str
            Beginning of the name of the file, for people.
        folder : Path | None
            Where engines are kept; by default ``~/.cache/anybatch/tensorrt``. If it cannot be
            written to, the engine is built at every start.

        Raises
        ------
        PresetError
            If TensorRT cannot build the engine. It prints the reason itself.
        """
        trt = importlib.import_module("tensorrt")
        folder = folder or Path.home() / ".cache" / "anybatch" / "tensorrt"
        begin = time.perf_counter()
        usual = min(self._largest, max(self._smallest, self._largest * 3 // 4 // self._stride * self._stride))
        model = export(self._network, self._compute, usual)
        shapes = (
            (1, 3, self._smallest, self._smallest),
            (_USUAL_IMAGES, 3, self._largest, usual),
            (_MAX_IMAGES, 3, self._largest, self._largest),
        )
        gpu = torch.cuda.get_device_name(self._device)
        key = hashlib.sha256(model)
        key.update(repr((trt.__version__, gpu, shapes)).encode())
        file = folder / f"{name}-{key.hexdigest()[:16]}.engine"
        with torch.cuda.device(self._device):
            # Its own logger, not one that calls Python: TensorRT logs from threads of its own while it builds.
            self._log: Any = trt.Logger(trt.Logger.ERROR)
            self._runtime: Any = trt.Runtime(self._log)
            engine = self._runtime.deserialize_cuda_engine(file.read_bytes()) if file.is_file() else None
            is_built = engine is None
            if is_built:
                _logger.info("tensorrt_build_started", gpu=gpu, hint="takes from 20 seconds to a few minutes, once")
                content = self._build(trt, model, shapes)
                engine = self._runtime.deserialize_cuda_engine(content)
                if engine is None:
                    raise PresetError("TensorRT cannot load the engine it has built; its message above says why.")
                _save(content, file)
            self._engine: Any = engine
            self._context: Any = engine.create_execution_context()
            # In the default stream, TensorRT waits for the GPU more often.
            self._stream: torch.cuda.Stream = torch.cuda.Stream(self._device)
        self._outputs: tuple[str, ...] = _OUTPUTS[: engine.num_io_tensors - 1]
        _logger.info("tensorrt_ready", file=str(file), built=is_built, seconds=round(time.perf_counter() - begin, 1))

    def run(self, pixels: torch.Tensor) -> Rows | None:
        """Run a batch, if the engine takes its shape.

        Does not wait for the GPU. Work queued in the current stream afterwards sees the results.

        Parameters
        ----------
        pixels : torch.Tensor
            ``(images, 3, height, width)`` of type ``uint8``, on the GPU.

        Returns
        -------
        Rows | None
            What `compute` returns, in new tensors, or ``None`` for a batch that is
            too large or images that are too small.

        Raises
        ------
        RuntimeError
            If TensorRT refuses the batch.
        """
        images, _, *sides = pixels.shape
        if images > _MAX_IMAGES or not all(self._takes(side) for side in sides):
            return None
        shape = tuple(pixels.shape)
        if shape != self._shape:
            self._shape = None
            if not self._context.set_input_shape(_INPUT, shape):
                raise RuntimeError(f"TensorRT does not take a batch of {shape}.")
            self._output_shapes = [tuple(self._context.get_tensor_shape(name)) for name in self._outputs]
            self._shape = shape
        # ! TensorRT gets only addresses. A tensor whose axes were swapped has its values in another order in memory.
        pixels = pixels.contiguous()
        outputs = [torch.empty(size, dtype=torch.float32, device=self._device) for size in self._output_shapes]
        for name, tensor in zip((_INPUT, *self._outputs), (pixels, *outputs), strict=True):
            _ = self._context.set_tensor_address(name, tensor.data_ptr())
        # The current stream waits for the engine, so whatever reuses the memory of these tensors comes after it.
        current = torch.cuda.current_stream(self._device)
        self._stream.wait_stream(current)
        with torch.cuda.device(self._device):
            is_queued = self._context.execute_async_v3(self._stream.cuda_stream)
        current.wait_stream(self._stream)
        if not is_queued:
            raise RuntimeError(f"TensorRT could not run a batch of {shape}.")
        return outputs[0], outputs[1] if len(outputs) > 1 else None

    def _takes(self, side: int) -> bool:
        """Tell whether the engine takes images with such a side.

        Parameters
        ----------
        side : int
            Height or width.

        Returns
        -------
        bool
            Whether it fits.
        """
        return self._smallest <= side <= self._largest and side % self._stride == 0

    def _build(self, trt: ModuleType, model: bytes, shapes: tuple[tuple[int, ...], ...]) -> bytes:
        """Build the engine.

        Parameters
        ----------
        trt : ModuleType
            The package ``tensorrt``.
        model : bytes
            ONNX file.
        shapes : tuple[tuple[int, ...], ...]
            Smallest, usual, and largest batch.

        Returns
        -------
        bytes
            Engine to save and to load.

        Raises
        ------
        PresetError
            If TensorRT does not understand the file or fails to build the engine.
        """
        builder = trt.Builder(self._log)
        network, config = builder.create_network(), builder.create_builder_config()
        parser = trt.OnnxParser(network, self._log)
        if not parser.parse(model):
            raise PresetError("TensorRT cannot read this network; its message above says why. Leave out --tensorrt.")
        profile = builder.create_optimization_profile()
        smallest, usual, largest = shapes
        profile.set_shape(_INPUT, min=smallest, opt=usual, max=largest)
        _ = config.add_optimization_profile(profile)
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            raise PresetError("TensorRT cannot build this network; its message above says why. Leave out --tensorrt.")
        return bytes(engine)


def _head(network: BaseModel) -> Detect:
    """Find the last layer of a network, which computes the boxes.

    Parameters
    ----------
    network : BaseModel
        Network for detection or segmentation.

    Returns
    -------
    Detect
        Its head.
    """
    return cast(Detect, cast(torch.nn.Sequential, network.model)[-1])


def _smallest_side(network: BaseModel, stride: int) -> int:
    """Find the smallest image that an engine can take.

    A network without NMS returns the best ``max_det`` of its cells, and the engine
    always as many, so an image must have that many cells.

    Parameters
    ----------
    network : BaseModel
        Network for detection or segmentation.
    stride : int
        Sides of an image are multiples of it.

    Returns
    -------
    int
        Side in pixels.
    """
    head = _head(network)
    if not head.end2end:
        return stride
    side = stride
    while sum((side // int(step)) ** 2 for step in head.stride) < head.max_det:
        side += stride
    return side


def _save(content: bytes, file: Path) -> None:
    """Write an engine to the disk, or log why that is not possible.

    Parameters
    ----------
    content : bytes
        Engine.
    file : Path
        Where to put it. It appears there complete or not at all, also when two servers
        start at once.
    """
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as part:
            _ = part.write(content)
        os.replace(part.name, file)
    except OSError as exc:
        _logger.warning("tensorrt_engine_not_saved", file=str(file), reason=str(exc), hint="it is built at every start")
