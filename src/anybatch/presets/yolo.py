"""YOLO detection, instance segmentation, and classification, on ultralytics.

::

    image ── letterbox ──> forward (batched) ── candidates ──> NMS ── masks ──> result
             CPU pool      model thread                        CPU pool

Every request has its own thresholds, so a batch cannot share one NMS call.
Instead, the batched stage drops the boxes below each request's ``conf`` while
they are still on the GPU, and the rest is done per image in the CPU pool.

ultralytics is licensed under AGPL-3.0. It is an optional dependency, and
whoever serves this preset has to follow that license or buy another one.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, cast, override

import cv2
import numpy as np
import numpy.typing as npt
import torch
from PIL import Image as PilImage
from pydantic import Field
from torchvision.transforms import Compose
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox, classify_transforms
from ultralytics.nn.autobackend import check_class_names
from ultralytics.nn.tasks import BaseModel
from ultralytics.utils import LOGGER, ops
from ultralytics.utils.nms import non_max_suppression

from anybatch.inputs import Image
from anybatch.model import Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.classification import ClassifyParams, describe_classes
from anybatch.presets.devices import resolve_device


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
    candidates : torch.Tensor
        Boxes above the threshold, before NMS, in the layout of ultralytics:
        ``(1, 4 + classes + masks, n)``, or ``(1, n, 6 + masks)`` for models
        without NMS.
    prototypes : torch.Tensor | None
        Mask prototypes ``(masks, h, w)`` of a segmentation model.
    """

    candidates: torch.Tensor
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


class _Yolo[P: DetectParams](Model[Image, P]):
    """What detection and segmentation have in common.

    Parameters
    ----------
    weights : str
        Path of a ``.pt`` file, or a name ultralytics can download.
    device : str
        PyTorch device, or ``"auto"``.
    imgsz : int
        Longer side of the image given to the network.
    half : bool
        Use 16-bit floats; faster on most GPUs.
    """

    def __init__(self, weights: str, *, device: str = "auto", imgsz: int = 640, half: bool = False) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._imgsz: int = imgsz
        self._dtype: torch.dtype = torch.float16 if half else torch.float32

    @override
    def load(self) -> None:
        """Load the weights, move them to the device, and run once."""
        network = _load_network(self._weights, self._device, self._dtype)
        self._network: _Network = cast(_Network, cast(object, network))
        self._names: dict[int, str] = _class_names(network)
        self._end2end: bool = bool(getattr(network, "end2end", False))
        stride = max(32, int(self._network.stride.max()))
        # auto=True pads only up to the stride, as ultralytics does for a
        # single image. A fixed square would batch any shapes together but
        # give slightly different boxes.
        self._letterbox = LetterBox(self._imgsz, auto=True, stride=stride)
        blank = np.zeros((3, stride, stride), dtype=np.uint8)
        _ = self.forward.direct([_Prepared(blank, conf=0.99)])

    @batched(max_batch_size=16, max_wait_ms=5, key=_shape)
    def forward(self, batch: list[_Prepared]) -> list[_Raw]:
        """Run the network on images of one shape.

        Parameters
        ----------
        batch : list[_Prepared]
            Letterboxed images.

        Returns
        -------
        list[_Raw]
            Candidates of each image.
        """
        with torch.inference_mode():
            pixels = torch.from_numpy(np.stack([item.pixels for item in batch])).to(self._device)
            predictions, prototypes = _split_predictions(self._network(pixels.to(self._dtype) / 255))
            results: list[_Raw] = []
            for index, item in enumerate(batch):
                boxes = predictions[index]
                if self._end2end:
                    kept = boxes[boxes[:, 4] > item.conf]
                else:
                    scores = boxes[4 : 4 + len(self._names)].amax(0)
                    kept = boxes[:, scores > item.conf]
                prototype = None if prototypes is None else prototypes[index].float().cpu()
                results.append(_Raw(kept[None].float().cpu(), prototype))
            return results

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
        padded = cast(Image, self._letterbox(image=image))
        return _Prepared(np.ascontiguousarray(padded.transpose(2, 0, 1)), conf)

    def _suppress(self, raw: _Raw, params: P) -> torch.Tensor:
        """Remove duplicate boxes.

        Parameters
        ----------
        raw : _Raw
            Candidates of one image.
        params : P
            Parameters of the request.

        Returns
        -------
        torch.Tensor
            ``(n, 6 + masks)``: corners in the letterboxed image, score,
            class, and mask coefficients; best first.
        """
        with torch.inference_mode():
            kept = non_max_suppression(
                raw.candidates,
                params.conf,
                params.iou,
                classes=params.classes,
                max_det=params.max_det,
                nc=len(self._names),
                end2end=self._end2end,
            )
        # A clone leaves inference mode, so that callers may write into it.
        return cast(list[torch.Tensor], kept)[0].clone()

    def _describe(self, boxes: torch.Tensor) -> list[dict[str, object]]:
        """Convert boxes to the response format.

        Parameters
        ----------
        boxes : torch.Tensor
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
        return await self.offload(self._finish, raw, params, _size(prepared.pixels[0]), _size(item))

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
        return await self.offload(self._finish, raw, params, _size(prepared.pixels[0]), _size(item))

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
        boxes = self._suppress(raw, params)
        coefficients = boxes[:, 6:]
        scaled = _to_original(boxes[:, :4].clone(), padded, original)
        # Outlines are traced at the network's resolution and scaled.
        small = ops.process_mask(raw.prototypes, coefficients, boxes[:, :4], padded, upsample=True).numpy()
        boxes[:, :4] = scaled
        detections: list[dict[str, object]] = []
        for index, detection in enumerate(self._describe(boxes)):
            if params.mask_format == "polygon":
                points = _outlines(small[index], padded, original)
                mask: dict[str, object] | None = {"format": "polygon", "points": points} if points else None
            else:
                mask = _encode(raw.prototypes, coefficients[[index]], scaled[[index]], original)
            if mask is not None:
                detections.append({**detection, "mask": mask})
        return {"width": original[1], "height": original[0], "detections": detections}


class YoloClassifier(Model[Image, ClassifyParams]):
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
    """

    task = "classify"

    def __init__(self, weights: str, *, device: str = "auto", imgsz: int = 224, half: bool = False) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._imgsz: int = imgsz
        self._dtype: torch.dtype = torch.float16 if half else torch.float32

    @override
    def load(self) -> None:
        """Load the weights, move them to the device, and run once."""
        network = _load_network(self._weights, self._device, self._dtype)
        self._network: torch.nn.Module = network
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

    @batched(max_batch_size=32, max_wait_ms=5)
    def forward(self, images: list[torch.Tensor]) -> list[npt.NDArray[np.float32]]:
        """Classify a batch.

        Parameters
        ----------
        images : list[torch.Tensor]
            Preprocessed images.

        Returns
        -------
        list[npt.NDArray[np.float32]]
            Probability of every class for each image.
        """
        with torch.inference_mode():
            output = self._network(torch.stack(images).to(self._device, self._dtype))
            probabilities = cast(torch.Tensor, output[0] if isinstance(output, tuple | list) else output)
            return list(probabilities.float().cpu().numpy())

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
    weights: str, *, device: str = "auto", imgsz: int | None = None, half: bool = False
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

    Returns
    -------
    YoloDetector | YoloSegmenter | YoloClassifier
        Model, not loaded.

    Raises
    ------
    PresetError
        If the weights are for another task.
    """
    # ultralytics prints to stdout through a handler of its own, which would
    # break the JSON log. Its warnings now take the same path as all others.
    LOGGER.handlers.clear()
    LOGGER.propagate = True
    LOGGER.setLevel("WARNING")
    # Reads the file a second time in load(), but the task decides the class,
    # and with it the endpoint, before the engine starts.
    task = YOLO(weights).task
    if task == "detect":
        return YoloDetector(weights, device=device, imgsz=imgsz or 640, half=half)
    if task == "segment":
        return YoloSegmenter(weights, device=device, imgsz=imgsz or 640, half=half)
    if task == "classify":
        return YoloClassifier(weights, device=device, imgsz=imgsz or 224, half=half)
    raise PresetError(f"{weights} is a {task} model; the yolo preset supports detect, segment, and classify.")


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
    return network.fuse(verbose=False).eval().to(device, dtype)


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


def _to_original(boxes: torch.Tensor, padded: tuple[int, int], original: tuple[int, int]) -> torch.Tensor:
    """Move boxes from the letterboxed to the original image.

    Parameters
    ----------
    boxes : torch.Tensor
        Corners, ``(n, 4)``; may be changed in place.
    padded : tuple[int, int]
        Height and width of the letterboxed image.
    original : tuple[int, int]
        Height and width of the original image.

    Returns
    -------
    torch.Tensor
        Corners clipped to the original image.
    """
    return cast(torch.Tensor, ops.scale_boxes(padded, boxes, original))


def _class_names(network: BaseModel) -> dict[int, str]:
    """Read the class names of a network.

    Parameters
    ----------
    network : BaseModel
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
