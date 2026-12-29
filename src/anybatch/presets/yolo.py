"""YOLO detection, instance segmentation, and classification, on ultralytics.

::

    image ── letterbox ──> forward (batched) ── candidates ──> NMS ── masks ──> result
             CPU pool      model thread                        CPU pool

Every request has its own thresholds, so a batch cannot share one NMS call.
Instead, the batched stage only drops the boxes below each request's ``conf``, and
the rest is done per image in the CPU pool.

They are dropped after the batch has left the GPU. There, how many boxes stay is
known only when the network is done, and the next batch could not start before
that. Threads also compete for the GIL, so there is one copy per batch, and NMS is one call of torchvision per image rather
than ``non_max_suppression`` of ultralytics, which loops in Python over tiny
tensors. The integration tests compare the results with those of ultralytics.

The network comes from a ``.pt`` file and runs on PyTorch, or from an ``.onnx``
file exported by ultralytics and runs on ONNX Runtime. Everything around it is
the same.

ultralytics is licensed under AGPL-3.0. It is an optional dependency, and
whoever serves this preset has to follow that license or buy another one.
"""

import ast
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, override

import cv2
import numpy as np
import numpy.typing as npt
import structlog
import torch
from PIL import Image as PilImage
from pydantic import Field
from torchvision.ops import nms
from torchvision.transforms import Compose
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox, classify_transforms
from ultralytics.nn.autobackend import check_class_names
from ultralytics.nn.tasks import BaseModel
from ultralytics.utils import LOGGER, ops

from anybatch.inputs import Image, ReducedImage, full_size
from anybatch.model import Deferred, Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.classification import ClassifyParams, describe_classes
from anybatch.presets.decoding import pick_margin
from anybatch.presets.devices import (
    PreparesOnGpu,
    channels_last,
    finish_later,
    new_buffer,
    resolve_device,
    upload,
    upload_batch,
)
from anybatch.presets.yolo_graphs import YoloGraphs
from anybatch.presets.yolo_tensorrt import YoloEngine, check_installed

if TYPE_CHECKING:
    # onnxruntime is not among the packages of this preset.
    from anybatch.presets.onnx_session import OnnxSession

_logger = structlog.get_logger(__name__)

# Height and width of photos for which --cuda-graphs prepares the network, and the
# same turned: 1:1, 4:3, 3:2, and 16:9.
_USUAL_PHOTOS = ((1440, 1440), (1080, 1440), (960, 1440), (810, 1440))
# Both as in ultralytics. Boxes of different classes are moved apart by this
# many pixels per class, so that one NMS call keeps them from suppressing each
# other.
_CLASS_OFFSET = 7680
# Most boxes given to NMS, whose time grows with the square of their number.
_MOST_CANDIDATES = 30000


class DetectParams(Params):
    """Parameters of a detection request.

    Attributes
    ----------
    conf : float
        Lowest score to return.
    iou : float
        Boxes of one class that overlap more than this are merged. Has no
        effect on models without NMS, such as YOLO26.
    max_det : int
        Most detections per image.
    classes : list[int] | None
        Return only these class ids.
    """

    conf: float = Field(0.25, ge=0, le=1, description="Lowest score to return.")
    iou: float = Field(0.7, ge=0, le=1, description="Overlap above which boxes of one class are merged.")
    max_det: int = Field(300, ge=1, le=3000, description="Most detections per image.")
    classes: list[int] | None = Field(None, description="Return only these class ids.")


class SegmentParams(DetectParams):
    """Parameters of a segmentation request.

    Attributes
    ----------
    mask_format : Literal["polygon", "rle"]
        Polygons are compact and approximate: traced at the resolution of the
        network, with holes filled. ``"rle"`` is exact: COCO's uncompressed
        run-length encoding of the full image.
    """

    mask_format: Literal["polygon", "rle"] = Field("polygon", description="Outline, or exact COCO RLE.")


@dataclass(frozen=True, slots=True, eq=False)
class _Prepared:
    """An image ready for the network.

    Attributes
    ----------
    pixels : npt.NDArray[np.uint8]
        Letterboxed RGB, ``(3, height, width)``.
    conf : float
        Threshold of the request.
    """

    pixels: npt.NDArray[np.uint8]
    conf: float


@dataclass(frozen=True, slots=True, eq=False)
class _Raw:
    """Output of the network for one image, on the CPU.

    Attributes
    ----------
    candidates : npt.NDArray[np.float32]
        Boxes above the threshold, before NMS, ``(n, 6 + masks)``: corners in
        the letterboxed image, score, class, and mask coefficients.
    prototypes : torch.Tensor | None
        Mask prototypes ``(masks, h, w)`` of a segmentation model.
    """

    candidates: npt.NDArray[np.float32]
    prototypes: torch.Tensor | None


def _shape(item: _Prepared) -> tuple[int, ...]:
    """Group images that fit into one tensor.

    Parameters
    ----------
    item : _Prepared
        Letterboxed image.

    Returns
    -------
    tuple[int, ...]
        Shape of its pixels.
    """
    return item.pixels.shape


class _Network(Protocol):
    """The part of an ultralytics network that is used here."""

    names: dict[int, str]
    stride: torch.Tensor

    def __call__(self, batch: torch.Tensor) -> tuple[object, ...]:
        """Run the network.

        Parameters
        ----------
        batch : torch.Tensor
            Images, ``(n, 3, height, width)``, from 0 to 1.

        Returns
        -------
        tuple[object, ...]
            Predictions first; see :func:`_split_predictions`.
        """
        ...


class _OnnxNetwork:
    """A network exported to ONNX that can be called like a PyTorch one.

    Parameters
    ----------
    session : OnnxSession
        Model exported by ultralytics, which describes itself in the metadata.

    Attributes
    ----------
    names : dict[int, str]
        Class names, not yet translated from WordNet ids.
    stride : torch.Tensor
        Sides of an image must be multiples of it.
    end2end : bool
        Whether the outputs need no NMS: the network is built that way, or NMS
        was exported with it. The latter fixes ``iou`` and the lowest ``conf``.
    exported_size : tuple[int, int]
        Height and width the network was exported with.
    is_dynamic : bool
        Whether it takes other sizes as well.

    Raises
    ------
    PresetError
        If the network does not take RGB images.
    """

    def __init__(self, session: "OnnxSession") -> None:
        self._session: OnnxSession = session
        metadata = session.metadata
        channels = int(metadata.get("channels", "3"))
        if len(session.inputs) != 1 or channels != 3:
            raise PresetError(f"The model takes images with {channels} channels; only RGB is supported.")
        self.names: dict[int, str] = cast(dict[int, str], ast.literal_eval(metadata["names"]))
        self.stride: torch.Tensor = torch.tensor([float(metadata["stride"])])
        options = cast(dict[str, object], ast.literal_eval(metadata.get("args", "{}")))
        self.end2end: bool = metadata.get("end2end") == "True" or bool(options.get("nms"))
        if options.get("nms") and session.max_batch_size is None:
            # Exported NMS handles only as many images as it was exported for;
            # the rest of a larger batch would silently get no detections.
            session.max_batch_size = int(metadata.get("batch", "1"))
        height, width = session.inputs[0].shape[1:]
        self.is_dynamic: bool = height is None or width is None
        saved = cast(list[int], ast.literal_eval(metadata.get("imgsz", "[640, 640]")))
        self.exported_size: tuple[int, int] = (height or saved[0], width or saved[1])

    def __call__(self, batch: torch.Tensor) -> tuple[object, ...]:
        """Run the network.

        Parameters
        ----------
        batch : torch.Tensor
            Images, ``(n, 3, height, width)``, from 0 to 1, on the CPU.

        Returns
        -------
        tuple[object, ...]
            Predictions first, arranged as PyTorch networks return them.
        """
        outputs = self._session.run([batch.numpy()])
        first, *others = [torch.from_numpy(np.asarray(output)) for output in outputs.values()]
        return ((first, others[0]),) if others else (first,)

    def warn_if_slow(self) -> None:
        """Log what keeps the network slow; see :meth:`OnnxSession.warn_if_slow`."""
        self._session.warn_if_slow()

    def pick_size(self, imgsz: int | None) -> int | tuple[int, int]:
        """Decide the size of the images to prepare.

        Parameters
        ----------
        imgsz : int | None
            Size the operator asked for.

        Returns
        -------
        int | tuple[int, int]
            Longer side, or height and width if the network takes only that.

        Raises
        ------
        PresetError
            If the network cannot take the requested size.
        """
        if self.is_dynamic:
            return imgsz or max(self.exported_size)
        height, width = self.exported_size
        if imgsz is not None and (imgsz, imgsz) != self.exported_size:
            raise PresetError(f"The model was exported for {height}x{width} images only; leave out --imgsz.")
        return self.exported_size


class _Yolo[P: DetectParams](PreparesOnGpu, Model[Image, P]):
    """What detection and segmentation have in common.

    Parameters
    ----------
    weights : str
        Path of a ``.pt`` file, or a name ultralytics can download.
    device : str
        PyTorch device, or ``"auto"``.
    imgsz : int | tuple[int, int]
        Longer side of the image given to the network, or its exact height and
        width.
    half : bool
        Use 16-bit floats; faster on most GPUs.
    cuda_graphs : bool
        Record CUDA graphs; see :mod:`anybatch.presets.yolo_graphs`. Without a
        GPU it only logs a warning.
    tensorrt : bool
        Run the network on TensorRT; see :mod:`anybatch.presets.yolo_tensorrt`.
        Without a GPU it only logs a warning.
    decode_margin : float | None
        Decode large JPEG files at a reduced size that leaves at least this
        many times more pixels per side than the network takes. ``None`` for the full size.
    onnx : _OnnxNetwork | None
        Network to use instead of the weights. It has a device and a precision
        of its own; the others then refer to the code around it.
    """

    ahead_by_default = True

    def __init__(
        self,
        weights: str,
        *,
        device: str = "auto",
        imgsz: int | tuple[int, int] = 640,
        half: bool = False,
        cuda_graphs: bool = False,
        tensorrt: bool = False,
        decode_margin: float | None = None,
        onnx: _OnnxNetwork | None = None,
    ) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._imgsz: int | tuple[int, int] = imgsz
        self._cuda_graphs: bool = cuda_graphs
        self._tensorrt: bool = tensorrt
        self._decode_margin: float | None = decode_margin
        self._dtype: torch.dtype = torch.float16 if half else torch.float32
        self._onnx: _OnnxNetwork | None = onnx

    @override
    def load(self) -> None:
        """Load the weights, move them to the device, and run once."""
        if self._onnx is not None:
            self._onnx.warn_if_slow()
        network = self._onnx or _load_network(self._weights, self._device, self._dtype)
        self._network: _Network = cast(_Network, cast(object, network))
        self._names: dict[int, str] = _class_names(network)
        self._end2end: bool = bool(getattr(network, "end2end", False))
        stride = max(32, int(self._network.stride.max()))
        # auto=True pads only up to the stride, as ultralytics does for a
        # single image. A fixed square would batch any shapes together but
        # give slightly different boxes. A network of a fixed size needs it.
        is_fixed = self._onnx is not None and not self._onnx.is_dynamic
        self._letterbox = LetterBox(self._imgsz, auto=not is_fixed, stride=stride)
        size = self._onnx.exported_size if self._onnx is not None else (stride, stride)
        blank = np.zeros((3, *size), dtype=np.uint8)
        self._faster: YoloGraphs | YoloEngine | None = None
        _ = self.forward.direct([_Prepared(blank, conf=0.99)])
        if not (self._cuda_graphs or self._tensorrt):
            return
        if self._device.type != "cuda":
            option = "tensorrt" if self._tensorrt else "cuda_graphs"
            _logger.warning(f"{option}_ignored", reason="there is no NVIDIA GPU", device=str(self._device))
            return
        assert isinstance(network, BaseModel), "create() takes the options only for .pt files"
        if self._tensorrt:
            assert isinstance(self._imgsz, int), "only ONNX files have a height and a width"
            engine = YoloEngine(network, self._compute, self._device, self._imgsz)
            engine.prepare(Path(self._weights).stem)
            self._faster = engine
            # The first batch of an engine is slower.
            height, width = self._usual_sizes()[0]
            _ = self.forward.direct([_Prepared(np.zeros((3, height, width), np.uint8), conf=0.99)])
        else:
            graphs = YoloGraphs(network, self._compute, self._device)
            graphs.record(self._usual_sizes())
            self._faster = graphs

    @batched(max_batch_size=16, max_wait_ms=0, key=_shape)
    def forward(self, batch: list[_Prepared]) -> Iterable[_Raw] | Deferred[_Raw]:
        """Run the network on images of one shape.

        Parameters
        ----------
        batch : list[_Prepared]
            Letterboxed images.

        Returns
        -------
        Iterable[_Raw] | Deferred[_Raw]
            Candidates of each image.
        """
        with torch.inference_mode():
            pixels = new_buffer((len(batch), *batch[0].pixels.shape), torch.uint8, ahead=self._ahead)
            _ = np.stack([item.pixels for item in batch], out=pixels.numpy())
            pixels = upload(pixels, self._device, ahead=self._ahead)
            found = self._faster.run(pixels) if self._faster is not None else None
            rows, prototypes = found or self._compute(pixels)

        def finish(rows: torch.Tensor, prototypes: torch.Tensor | None = None) -> Iterable[_Raw]:
            for index, (item, boxes) in enumerate(zip(batch, rows.numpy(), strict=True)):
                found = boxes[boxes[:, 4] > np.float32(item.conf)]
                yield _Raw(found, None if prototypes is None else prototypes[index])

        return finish_later((rows,) if prototypes is None else (rows, prototypes), finish, ahead=self._ahead)

    def least_image_scale(self, height: int, width: int) -> float:
        """Tell to what scale an image is shrunk; see :class:`anybatch.model.ShrinksImages`.

        Parameters
        ----------
        height : int
            Height of the image.
        width : int
            Its width.

        Returns
        -------
        float
            The scale; 1 without ``decode_margin``.
        """
        return 1.0 if self._decode_margin is None else self._decode_margin * self._letterbox_scale(height, width)

    def _letterbox_scale(self, height: int, width: int) -> float:
        """Compute the scale that ``LetterBox`` applies to an image.

        Parameters
        ----------
        height : int
            Height of the image.
        width : int
            Its width.

        Returns
        -------
        float
            The scale.
        """
        target = (self._imgsz, self._imgsz) if isinstance(self._imgsz, int) else self._imgsz
        return min(target[0] / height, target[1] / width)

    def _usual_sizes(self) -> list[tuple[int, int]]:
        """Find what photos of the usual proportions become for the network.

        Returns
        -------
        list[tuple[int, int]]
            Heights and widths after resizing; may repeat.
        """
        photos = [np.zeros((*size, 3), np.uint8) for usual in _USUAL_PHOTOS for size in (usual, usual[::-1])]
        return [_size(self._prepare(photo, conf=0.99).pixels[0]) for photo in photos]

    def _compute(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run the network and arrange its output.

        Parameters
        ----------
        pixels : torch.Tensor
            ``(images, 3, height, width)`` of type ``uint8``, on the device.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor | None]
            All boxes, as from :meth:`_arrange`, and mask prototypes of the
            batch, both as 32-bit floats.
        """
        batch = pixels.to(self._dtype) / 255
        if self._onnx is None:
            batch = channels_last(batch)
        predictions, prototypes = _split_predictions(self._network(batch))
        return self._arrange(predictions), None if prototypes is None else prototypes.float()

    def _arrange(self, predictions: torch.Tensor) -> torch.Tensor:
        """Give the output of any network the columns of :attr:`_Raw.candidates`.

        Parameters
        ----------
        predictions : torch.Tensor
            Output of the network: ``(images, 4 + classes + masks, n)`` with
            centers and sizes, or ``(images, n, 6 + masks)`` for models without
            NMS.

        Returns
        -------
        torch.Tensor
            All boxes of each image, ``(images, n, 6 + masks)``.
        """
        if self._end2end:
            return predictions.float()
        masks = 4 + len(self._names)
        scores, labels = predictions[:, 4:masks].max(1)
        found = predictions.transpose(1, 2)
        # Not xywh2xyxy() of ultralytics: it writes into a tensor in two steps, which
        # an exported network would do too.
        centers, half = found[..., :2].float(), found[..., 2:4].float() / 2
        columns = (
            centers - half,
            centers + half,
            scores[..., None].float(),
            labels[..., None].float(),
            found[..., masks:].float(),
        )
        return torch.cat(columns, -1)

    def _prepare(self, image: Image, conf: float) -> _Prepared:
        """Resize and pad an image.

        Parameters
        ----------
        image : Image
            RGB image.
        conf : float
            Threshold of the request.

        Returns
        -------
        _Prepared
            Input of :meth:`forward`.
        """
        if isinstance(image, ReducedImage):
            # Resized here to the size computed from the full image. Computed from
            # the reduced one, it could be a pixel off, and the boxes with it.
            height, width = image.full_size
            scale = self._letterbox_scale(height, width)
            size = (max(round(width * scale), 1), max(round(height * scale), 1))
            image = cast(Image, cv2.resize(image, size, interpolation=cv2.INTER_LINEAR))
        padded = cast(Image, self._letterbox(image=image))
        return _Prepared(np.ascontiguousarray(padded.transpose(2, 0, 1)), conf)

    def _suppress(self, raw: _Raw, params: P) -> npt.NDArray[np.float32]:
        """Remove duplicate boxes.

        Parameters
        ----------
        raw : _Raw
            Candidates of one image.
        params : P
            Parameters of the request.

        Returns
        -------
        npt.NDArray[np.float32]
            The rows of ``raw.candidates`` to return, best first; a copy.
        """
        boxes = raw.candidates
        if params.classes is not None:
            boxes = boxes[np.isin(boxes[:, 5], params.classes)]
        if self._end2end:
            return boxes[: params.max_det].copy()
        if len(boxes) > _MOST_CANDIDATES:
            boxes = boxes[np.argsort(-boxes[:, 4], kind="stable")[:_MOST_CANDIDATES]]
        apart = boxes[:, :4] + boxes[:, 5:6] * np.float32(_CLASS_OFFSET)
        kept = nms(torch.from_numpy(apart), torch.from_numpy(boxes[:, 4].copy()), params.iou)
        return boxes[kept[: params.max_det].numpy()]

    def _describe(self, boxes: npt.NDArray[np.float32]) -> list[dict[str, object]]:
        """Convert boxes to the response format.

        Parameters
        ----------
        boxes : npt.NDArray[np.float32]
            Rows of corners in the original image, score, and class.

        Returns
        -------
        list[dict[str, object]]
            One detection per row.
        """
        return [
            {
                "label": self._names[int(row[5])],
                "label_id": int(row[5]),
                "score": round(row[4], 4),
                "box": [round(value, 2) for value in row[:4]],
            }
            for row in boxes[:, :6].tolist()
        ]


class YoloDetector(_Yolo[DetectParams]):
    """Object detection."""

    task = "detect"

    @override
    async def run(self, item: Image, params: DetectParams) -> dict[str, object]:
        """Detect objects in one image.

        Parameters
        ----------
        item : Image
            RGB image.
        params : DetectParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            Image size and ``detections``.
        """
        prepared = await self.offload(self._prepare, item, params.conf)
        raw = await self.forward(prepared)
        return await self.offload(self._finish, raw, params, _size(prepared.pixels[0]), full_size(item))

    def _finish(
        self, raw: _Raw, params: DetectParams, padded: tuple[int, int], original: tuple[int, int]
    ) -> dict[str, object]:
        """Turn candidates into the response.

        Parameters
        ----------
        raw : _Raw
            Output of the network.
        params : DetectParams
            Parameters of the request.
        padded : tuple[int, int]
            Height and width of the letterboxed image.
        original : tuple[int, int]
            Height and width of the original image.

        Returns
        -------
        dict[str, object]
            Image size and detections.
        """
        boxes = self._suppress(raw, params)
        boxes[:, :4] = _to_original(boxes[:, :4], padded, original)
        return {"width": original[1], "height": original[0], "detections": self._describe(boxes)}


class YoloSegmenter(_Yolo[SegmentParams]):
    """Instance segmentation."""

    task = "segment"

    @override
    async def run(self, item: Image, params: SegmentParams) -> dict[str, object]:
        """Find objects and their masks in one image.

        Parameters
        ----------
        item : Image
            RGB image.
        params : SegmentParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            Image size and ``detections`` with a ``mask`` each.
        """
        prepared = await self.offload(self._prepare, item, params.conf)
        raw = await self.forward(prepared)
        return await self.offload(self._finish, raw, params, _size(prepared.pixels[0]), full_size(item))

    def _finish(
        self, raw: _Raw, params: SegmentParams, padded: tuple[int, int], original: tuple[int, int]
    ) -> dict[str, object]:
        """Turn candidates and prototypes into the response.

        Parameters
        ----------
        raw : _Raw
            Output of the network.
        params : SegmentParams
            Parameters of the request.
        padded : tuple[int, int]
            Height and width of the letterboxed image.
        original : tuple[int, int]
            Height and width of the original image.

        Returns
        -------
        dict[str, object]
            Image size and detections. An object whose mask is empty is left
            out, as ultralytics does.
        """
        assert raw.prototypes is not None, "a segmentation network always returns prototypes"
        kept = self._suppress(raw, params)
        boxes = torch.from_numpy(kept)
        coefficients = boxes[:, 6:]
        scaled = _to_original(boxes[:, :4].clone(), padded, original)
        # Outlines are traced at the network's resolution and scaled.
        small = ops.process_mask(raw.prototypes, coefficients, boxes[:, :4], padded, upsample=True).numpy()
        boxes[:, :4] = scaled
        detections: list[dict[str, object]] = []
        for index, detection in enumerate(self._describe(kept)):
            if params.mask_format == "polygon":
                points = _outlines(small[index], padded, original)
                mask: dict[str, object] | None = {"format": "polygon", "points": points} if points else None
            else:
                mask = _encode(raw.prototypes, coefficients[[index]], scaled[[index]], original)
            if mask is not None:
                detections.append({**detection, "mask": mask})
        return {"width": original[1], "height": original[0], "detections": detections}


class YoloClassifier(PreparesOnGpu, Model[Image, ClassifyParams]):
    """Image classification.

    Parameters
    ----------
    weights : str
        Path of a ``.pt`` file, or a name ultralytics can download.
    device : str
        PyTorch device, or ``"auto"``.
    imgsz : int
        Side of the square given to the network.
    half : bool
        Use 16-bit floats.
    decode_margin : float | None
        Decode large JPEG files at a reduced size that leaves at least this
        many times more pixels per side than the network takes. ``None`` for the full size.
    onnx : _OnnxNetwork | None
        Network to use instead of the weights.
    """

    task = "classify"
    ahead_by_default = True

    def __init__(
        self,
        weights: str,
        *,
        device: str = "auto",
        imgsz: int = 224,
        half: bool = False,
        decode_margin: float | None = None,
        onnx: _OnnxNetwork | None = None,
    ) -> None:
        self._onnx: _OnnxNetwork | None = onnx
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._imgsz: int = imgsz
        self._decode_margin: float | None = decode_margin
        self._dtype: torch.dtype = torch.float16 if half else torch.float32

    @override
    def load(self) -> None:
        """Load the weights, move them to the device, and run once."""
        if self._onnx is not None:
            self._onnx.warn_if_slow()
        network = self._onnx or _load_network(self._weights, self._device, self._dtype)
        self._network: Callable[[torch.Tensor], object] = network
        names = _class_names(network)
        self._names: list[str] = [names[index] for index in range(len(names))]
        # The transforms saved with the weights fit the size they were trained on.
        saved = cast(Compose | None, getattr(network, "transforms", None))
        size = None if saved is None else getattr(saved.transforms[0], "size", None)
        fits = saved is not None and size in (self._imgsz, (self._imgsz, self._imgsz), [self._imgsz, self._imgsz])
        self._transform = cast(
            Callable[[PilImage.Image], torch.Tensor], saved if fits else classify_transforms(self._imgsz)
        )
        _ = self.forward.direct([torch.zeros(3, self._imgsz, self._imgsz)])

    def least_image_scale(self, height: int, width: int) -> float:
        """Tell to what scale an image is shrunk; see :class:`anybatch.model.ShrinksImages`.

        Parameters
        ----------
        height : int
            Height of the image.
        width : int
            Its width.

        Returns
        -------
        float
            The scale; 1 without ``decode_margin``.
        """
        return 1.0 if self._decode_margin is None else self._decode_margin * self._imgsz / min(height, width)

    @batched(max_batch_size=32, max_wait_ms=0)
    def forward(
        self, images: list[torch.Tensor]
    ) -> Iterable[npt.NDArray[np.float32]] | Deferred[npt.NDArray[np.float32]]:
        """Classify a batch.

        Parameters
        ----------
        images : list[torch.Tensor]
            Preprocessed images.

        Returns
        -------
        Iterable[npt.NDArray[np.float32]] | Deferred[npt.NDArray[np.float32]]
            Probability of every class for each image.
        """
        with torch.inference_mode():
            pixels = upload_batch(images, self._dtype, self._device, ahead=self._ahead)
            output = self._network(pixels if self._onnx is not None else channels_last(pixels))
            probabilities = cast(torch.Tensor, output[0] if isinstance(output, tuple | list) else output)
            return finish_later((probabilities.float(),), torch.Tensor.numpy, ahead=self._ahead)

    @override
    async def run(self, item: Image, params: ClassifyParams) -> dict[str, object]:
        """Classify one image.

        Parameters
        ----------
        item : Image
            RGB image.
        params : ClassifyParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            The best class, and the runners-up under ``top``.
        """
        pixels = await self.offload(lambda: self._transform(PilImage.fromarray(item)))
        return describe_classes(await self.forward(pixels), self._names, params)


def create(
    weights: str,
    *,
    device: str = "auto",
    imgsz: int | None = None,
    half: bool = False,
    cuda_graphs: bool = False,
    tensorrt: bool = False,
    fast_decode: bool = False,
    decode_margin: float | None = None,
) -> YoloDetector | YoloSegmenter | YoloClassifier:
    """Create the model that fits the weights.

    Parameters
    ----------
    weights : str
        Path of a ``.pt`` file, or a name such as ``yolo11n.pt``, which
        ultralytics downloads into the current directory.
    device : str
        PyTorch device; ``"auto"`` takes a GPU if there is one.
    imgsz : int | None
        Size of the image given to the network. By default 640, or 224 for
        classification.
    half : bool
        Use 16-bit floats.
    cuda_graphs : bool
        Record CUDA graphs; only for detection and segmentation.
    tensorrt : bool
        Run the network on TensorRT; only for detection and segmentation, and
        instead of CUDA graphs.
    fast_decode : bool
        Decode large JPEG files at a reduced size. Results change slightly.
    decode_margin : float | None
        With `fast_decode`, how many times more pixels per side to leave than
        the network takes. By default 2.

    Returns
    -------
    YoloDetector | YoloSegmenter | YoloClassifier
        Model, not loaded.

    Raises
    ------
    PresetError
        If the weights are for another task, `cuda_graphs` or `tensorrt` is given
        for a classifier, both are given, or TensorRT is not installed,
        or `decode_margin` does not fit.
    """
    margin = pick_margin(fast_decode, decode_margin)
    if weights.endswith(".onnx"):
        raise PresetError(f"Serve ONNX files without naming the preset: anybatch serve {weights}")
    if tensorrt and cuda_graphs:
        raise PresetError("--tensorrt runs the network without PyTorch, so leave out --cuda-graphs.")
    if tensorrt and resolve_device(device).type == "cuda":
        check_installed()
    _redirect_logs()
    # Reads the file a second time in load(), but the task decides the class,
    # and with it the endpoint, before the engine starts.
    task = YOLO(weights).task
    if task == "detect":
        return YoloDetector(
            weights,
            device=device,
            imgsz=imgsz or 640,
            half=half,
            cuda_graphs=cuda_graphs,
            tensorrt=tensorrt,
            decode_margin=margin,
        )
    if task == "segment":
        return YoloSegmenter(
            weights,
            device=device,
            imgsz=imgsz or 640,
            half=half,
            cuda_graphs=cuda_graphs,
            tensorrt=tensorrt,
            decode_margin=margin,
        )
    if task == "classify":
        if cuda_graphs or tensorrt:
            option = "--tensorrt" if tensorrt else "--cuda-graphs"
            raise PresetError(f"{option} is only for detection and segmentation; leave it out for a classifier.")
        return YoloClassifier(weights, device=device, imgsz=imgsz or 224, half=half, decode_margin=margin)
    raise PresetError(f"{weights} is a {task} model; the yolo preset supports detect, segment, and classify.")


def create_from_onnx(session: "OnnxSession", *, imgsz: int | None) -> YoloDetector | YoloSegmenter | YoloClassifier:
    """Create the model that fits a file exported by ultralytics.

    Parameters
    ----------
    session : OnnxSession
        Opened file.
    imgsz : int | None
        Size of the image given to the network. By default the one it was
        exported with.

    Returns
    -------
    YoloDetector | YoloSegmenter | YoloClassifier
        Model, not loaded.

    Raises
    ------
    PresetError
        If the file is for another task, or for another size of images.
    """
    # Here because presets.onnx_session needs a package of another extra.
    from anybatch.presets.onnx_session import with_batch_limit

    _redirect_logs()
    network = _OnnxNetwork(session)
    size = network.pick_size(imgsz)
    task = session.metadata["task"]
    if task == "classify":
        side = size if isinstance(size, int) else size[0]
        if size not in (side, (side, side)):
            raise PresetError("The classifier was exported for images that are not square, which is not supported.")
        classifier = with_batch_limit(YoloClassifier, session.max_batch_size)
        return classifier("", device="cpu", imgsz=side, onnx=network)
    if task not in ("detect", "segment"):
        raise PresetError(f"This is a {task} model; the yolo preset supports detect, segment, and classify.")
    cls: type[YoloDetector | YoloSegmenter] = YoloDetector if task == "detect" else YoloSegmenter
    return with_batch_limit(cls, session.max_batch_size)("", device="cpu", imgsz=size, onnx=network)


def _redirect_logs() -> None:
    """Send the log lines of ultralytics the same way as all others.

    It prints to stdout through a handler of its own, which would break a
    log in JSON.
    """
    LOGGER.handlers.clear()
    LOGGER.propagate = True
    LOGGER.setLevel("WARNING")


def _load_network(weights: str, device: torch.device, dtype: torch.dtype) -> BaseModel:
    """Load a network for inference.

    Parameters
    ----------
    weights : str
        Path of a ``.pt`` file, or a name ultralytics can download.
    device : torch.device
        Where to put it.
    dtype : torch.dtype
        Precision of its weights.

    Returns
    -------
    BaseModel
        The network, with batch normalization fused into the convolutions.
    """
    # ultralytics types the attribute for every way to create a YOLO; from a
    # .pt file it is always a BaseModel.
    network = cast(BaseModel, YOLO(weights).model)
    return network.fuse(verbose=False).eval().to(device, dtype).to(memory_format=torch.channels_last)


def _size(pixels: npt.NDArray[np.uint8]) -> tuple[int, int]:
    """Read the size of an image.

    Parameters
    ----------
    pixels : npt.NDArray[np.uint8]
        Array whose first two axes are height and width.

    Returns
    -------
    tuple[int, int]
        Height and width.
    """
    return pixels.shape[0], pixels.shape[1]


def _to_original[T: (torch.Tensor, npt.NDArray[np.float32])](
    boxes: T, padded: tuple[int, int], original: tuple[int, int]
) -> T:
    """Move boxes from the letterboxed to the original image.

    Parameters
    ----------
    boxes : T
        Corners, ``(n, 4)``; may be changed in place.
    padded : tuple[int, int]
        Height and width of the letterboxed image.
    original : tuple[int, int]
        Height and width of the original image.

    Returns
    -------
    T
        Corners clipped to the original image.
    """
    return cast(T, ops.scale_boxes(padded, boxes, original))


def _class_names(network: BaseModel | _OnnxNetwork) -> dict[int, str]:
    """Read the class names of a network.

    Parameters
    ----------
    network : BaseModel | _OnnxNetwork
        Loaded network.

    Returns
    -------
    dict[int, str]
        Names by class id. Models trained on ImageNet store WordNet ids such
        as ``n03769881``; ultralytics turns them into words, ``minibus``.
    """
    return dict(cast(dict[int, str], check_class_names(network.names)))


def _split_predictions(output: tuple[object, ...]) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Separate boxes from mask prototypes.

    Parameters
    ----------
    output : tuple[object, ...]
        ``(boxes, ...)`` for detection; ``((boxes, prototypes), ...)`` for
        segmentation.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor | None]
        Boxes and prototypes of the batch.
    """
    first = output[0]
    if isinstance(first, tuple):
        return cast(torch.Tensor, first[0]), cast(torch.Tensor, first[1])
    return cast(torch.Tensor, first), None


def _encode(
    prototypes: torch.Tensor, coefficients: torch.Tensor, box: torch.Tensor, original: tuple[int, int]
) -> dict[str, object] | None:
    """Compute the mask of one object in the original image.

    One at a time on purpose: 300 masks of a 12-megapixel photo would take
    3.6 GB together.

    Parameters
    ----------
    prototypes : torch.Tensor
        Mask prototypes of the image.
    coefficients : torch.Tensor
        Mask coefficients of the object, ``(1, masks)``.
    box : torch.Tensor
        Its corners in the original image, ``(1, 4)``.
    original : tuple[int, int]
        Height and width of the original image.

    Returns
    -------
    dict[str, object] | None
        The mask as RLE, or ``None`` if it is empty.
    """
    mask = ops.process_mask_native(prototypes, coefficients, box, original)[0].numpy()
    return {"format": "rle", "size": list(original), "counts": run_lengths(mask)} if mask.any() else None


def _outlines(
    mask: npt.NDArray[np.uint8], padded: tuple[int, int], original: tuple[int, int]
) -> list[npt.NDArray[np.float64]]:
    """Trace a mask and move it to the original image.

    Parameters
    ----------
    mask : npt.NDArray[np.uint8]
        Mask of the letterboxed image.
    padded : tuple[int, int]
        Its height and width.
    original : tuple[int, int]
        Height and width of the original image.

    Returns
    -------
    list[npt.NDArray[np.float64]]
        Polygons as ``(n, 2)`` arrays of x and y. An object that is partly
        covered can have several.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = [contour.reshape(-1, 2).astype(np.float32) for contour in contours if len(contour) >= 3]
    # float64, so that rounded values stay short in JSON: 204.2, not 204.19999.
    return [np.asarray(ops.scale_coords(padded, item, original), np.float64).round(1) for item in polygons]


def run_lengths(mask: npt.NDArray[np.uint8]) -> list[int]:
    """Encode a mask as COCO's uncompressed RLE.

    Parameters
    ----------
    mask : npt.NDArray[np.uint8]
        Zeros and ones, ``(height, width)``.

    Returns
    -------
    list[int]
        Lengths of alternating runs in column order, starting with zeros. The
        first length is 0 when the first pixel is set.

    Examples
    --------
    >>> run_lengths(np.array([[0, 1], [1, 1]], dtype=np.uint8))
    [1, 3]
    >>> run_lengths(np.array([[1, 0]], dtype=np.uint8))
    [0, 1, 1]
    """
    flat = np.asarray(mask, dtype=np.int8).ravel(order="F")
    edges = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate(([0], edges, [flat.size]))
    lengths = np.diff(bounds).tolist()
    return [0, *lengths] if flat.size and flat[0] else lengths
