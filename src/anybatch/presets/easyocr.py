"""EasyOCR in two stages.

::

    page ── resize ──> detect ── boxes, crops ──> recognize (batched) ── text
            CPU pool   model     CPU pool         model thread
                       thread

``easyocr.Reader.readtext`` recognizes the lines of one page at a time. Here
the lines of all pages in flight share batches.

Pages go through the detector one by one. On an RTX 5060 Ti a page took as
long in a batch as alone, but 4 scans of 1240x1754 at once needed about 3 GB
more memory, and 32 clients then got 13% to 18% fewer pages per second.

On a CPU, EasyOCR pads every line to the next multiple of its own height and
recognizes it alone. Lines are grouped by exactly that width here, so batching
does not change the text. The recognizer uses 32-bit floats, as with
``easyocr.Reader(quantize=False)``: 8-bit numbers, the default of EasyOCR on a
CPU, are scaled by the largest one in the batch, so a score would depend on the
other lines.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, cast, override

import cv2
import easyocr
import numpy as np
import numpy.typing as npt
import torch
from bidi.algorithm import get_display
from easyocr.craft_utils import adjustResultCoordinates, getDetBoxes
from easyocr.imgproc import normalizeMeanVariance, resize_aspect_ratio
from easyocr.recognition import AlignCollate, adjust_contrast_grey, recognizer_predict
from easyocr.utils import get_image_list, group_text_box
from PIL import Image as PilImage
from pydantic import Field

from anybatch.errors import InvalidInputError
from anybatch.inputs import Image
from anybatch.model import Model, Params, batched
from anybatch.presets.devices import channels_last, resolve_device

# Defaults of easyocr.Reader.readtext, for the settings that are not exposed.
_LINE_HEIGHT = 64
_MIN_BOX_SIDE = 20
_LOW_CONFIDENCE = 0.1
_TARGET_CONTRAST = 0.5


class OcrParams(Params):
    """Parameters of a text recognition request.

    Attributes
    ----------
    min_score : float
        Lowest score of a line to return.
    text_threshold : float
        How sure the detector must be that a region is text.
    low_text : float
        Lower bound for the edges of a region; smaller values give larger boxes.
    link_threshold : float
        How readily characters are joined into one line.
    """

    min_score: float = Field(0.0, ge=0, le=1, description="Lowest score of a line to return.")
    text_threshold: float = Field(0.7, ge=0, le=1, description="Confidence that a region is text.")
    low_text: float = Field(0.4, ge=0, le=1, description="Lower values give larger boxes.")
    link_threshold: float = Field(0.4, ge=0, le=1, description="Confidence that characters belong together.")


@dataclass(frozen=True, slots=True, eq=False)
class _Page:
    """A page ready for the detector.

    Attributes
    ----------
    pixels : npt.NDArray[np.float32]
        Resized, padded, and normalized, ``(3, height, width)``.
    scale : float
        Factor from detector coordinates to page coordinates, before the
        factor of two that the detector itself adds.
    gray : npt.NDArray[np.uint8]
        The page at full size, for cutting out lines.
    """

    pixels: npt.NDArray[np.float32]
    scale: float
    gray: npt.NDArray[np.uint8]


@dataclass(frozen=True, slots=True, eq=False)
class _Line:
    """A line cut out of a page.

    Attributes
    ----------
    polygon : list[list[float]]
        Corners on the page, clockwise from the top left.
    crop : npt.NDArray[np.uint8]
        Gray pixels, straightened.
    width : int
        Width to pad to; lines are batched by it.
    """

    polygon: list[list[float]]
    crop: npt.NDArray[np.uint8]
    width: int


def _page_shape(page: _Page) -> tuple[int, ...]:
    """Group pages that fit into one tensor.

    Parameters
    ----------
    page : _Page
        Prepared page.

    Returns
    -------
    tuple[int, ...]
        Shape of its pixels.
    """
    return page.pixels.shape


def _line_shape(line: torch.Tensor) -> tuple[int, ...]:
    """Group lines of equal padded width.

    Parameters
    ----------
    line : torch.Tensor
        Normalized line.

    Returns
    -------
    tuple[int, ...]
        Its shape.
    """
    return tuple(line.shape)


class _Reader(Protocol):
    """The untyped members of ``easyocr.Reader`` that are used here."""

    detector: torch.nn.Module
    recognizer: torch.nn.Module
    converter: object
    character: str
    lang_char: Sequence[str]
    model_lang: str


class _HalfNetwork(torch.nn.Module):
    """A network computed with 16-bit floats behind a 32-bit interface.

    EasyOCR itself feeds the recognizer and turns its output into scores. With
    16-bit logits it would also compute the probabilities with 16 bits.

    Parameters
    ----------
    network : torch.nn.Module
        Network of EasyOCR; it is converted in place.
    """

    def __init__(self, network: torch.nn.Module) -> None:
        super().__init__()
        self._network: torch.nn.Module = network.half()

    @override
    def forward(self, lines: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        """Compute the logits of a batch.

        Parameters
        ----------
        lines : torch.Tensor
            Normalized lines, ``(lines, 1, height, width)``.
        text : torch.Tensor
            Second argument of EasyOCR's recognizers, passed on as it is.

        Returns
        -------
        torch.Tensor
            Logits as 32-bit floats, ``(lines, steps, characters)``.
        """
        return self._network(lines.half(), text).float()


class EasyOcr(Model[Image, OcrParams]):
    """Text detection and recognition.

    Parameters
    ----------
    langs : tuple[str, ...]
        Language codes of EasyOCR, e.g. ``("ru", "en")``.
    device : str
        PyTorch device, or ``"auto"``.
    model_dir : str | None
        Folder with the weights. By default ``~/.EasyOCR``; missing weights
        are downloaded.
    canvas_size : int
        Pages with a longer side are shrunk to it for detection.
    half : bool
        Use 16-bit floats in both networks; meant for GPUs.
    """

    task = "ocr"

    def __init__(
        self,
        langs: tuple[str, ...] = ("en",),
        *,
        device: str = "auto",
        model_dir: str | None = None,
        canvas_size: int = 2560,
        half: bool = False,
    ) -> None:
        self._langs: tuple[str, ...] = langs
        self._device: torch.device = resolve_device(device)
        self._model_dir: str | None = model_dir
        self._canvas_size: int = canvas_size
        self._dtype: torch.dtype = torch.float16 if half else torch.float32

    @override
    def load(self) -> None:
        """Download the weights if needed and load both networks."""
        # `gpu` is annotated as bool but takes a device name as well.
        reader = cast(
            _Reader,
            easyocr.Reader(
                list(self._langs),
                gpu=cast(bool, str(self._device)),
                model_storage_directory=self._model_dir,
                verbose=False,
                quantize=False,
            ),
        )
        self._detector: torch.nn.Module = _unwrap(reader.detector).to(self._dtype)
        # With 16-bit floats, a page took 17% less time in this layout on an
        # RTX 5060 Ti; with 32-bit floats it made no difference there.
        _ = self._detector.to(memory_format=torch.channels_last)
        recognizer = _unwrap(reader.recognizer).eval()
        self._recognizer: torch.nn.Module = _HalfNetwork(recognizer) if self._dtype == torch.float16 else recognizer
        self._converter: object = reader.converter
        self._is_rtl: bool = reader.model_lang == "arabic"
        # The recognizer knows whole scripts; characters of languages that
        # were not asked for are never predicted.
        unwanted = set(reader.character) - set(reader.lang_char)
        self._ignored: list[int] = [reader.character.index(char) + 1 for char in unwanted]

    @batched(max_batch_size=1, max_wait_ms=0, key=_page_shape)
    def detect(self, pages: list[_Page]) -> list[npt.NDArray[np.float32]]:
        """Find text on pages of one shape.

        Parameters
        ----------
        pages : list[_Page]
            Prepared pages.

        Returns
        -------
        list[npt.NDArray[np.float32]]
            For each page, maps of text and of links between characters,
            ``(height, width, 2)``, at half resolution.
        """
        with torch.inference_mode():
            pixels = torch.from_numpy(np.stack([page.pixels for page in pages])).to(self._device, self._dtype)
            maps, _ = self._detector(channels_last(pixels))
            return list(maps.float().cpu().numpy())

    @batched(max_batch_size=64, max_wait_ms=5, key=_line_shape)
    def recognize(self, lines: list[torch.Tensor]) -> list[tuple[str, float]]:
        """Read lines of one width.

        Parameters
        ----------
        lines : list[torch.Tensor]
            Normalized lines, ``(1, height, width)``.

        Returns
        -------
        list[tuple[str, float]]
            Text and score of each line.
        """
        predictions = recognizer_predict(
            self._recognizer,
            self._converter,
            [torch.stack(lines)],
            lines[0].shape[2] // 10,
            self._ignored,
            {},
            device=str(self._device),
        )
        return [(str(text), float(score)) for text, score in predictions]

    @override
    async def run(self, item: Image, params: OcrParams) -> dict[str, object]:
        """Read one page.

        Parameters
        ----------
        item : Image
            RGB image.
        params : OcrParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            Full text and ``lines`` from top to bottom.
        """
        page = await self.offload(self._prepare, item)
        maps = await self.detect(page)
        lines = await self.offload(_cut_lines, page, maps, params)
        readings = await self._read(lines)
        found = [
            {"text": get_display(text) if self._is_rtl else text, "score": score, "polygon": line.polygon}
            for line, (text, score) in zip(lines, readings, strict=True)
            if score >= params.min_score
        ]
        return {"text": "\n".join(str(line["text"]) for line in found), "lines": found}

    async def _read(self, lines: list[_Line]) -> list[tuple[str, float]]:
        """Recognize lines; unclear ones get a second try with more contrast.

        Parameters
        ----------
        lines : list[_Line]
            Lines of one page.

        Returns
        -------
        list[tuple[str, float]]
            The better reading of each line.
        """
        readings = await self.recognize.map(await self.offload(lambda: [_normalize(line) for line in lines]))
        unclear = [index for index, (_, score) in enumerate(readings) if score < _LOW_CONFIDENCE]
        if unclear:
            enhanced = await self.offload(lambda: [_normalize(lines[index], enhance=True) for index in unclear])
            for index, second in zip(unclear, await self.recognize.map(enhanced), strict=True):
                if second[1] >= readings[index][1]:
                    readings[index] = second
        return readings

    def _prepare(self, image: Image) -> _Page:
        """Resize and normalize a page for the detector.

        Parameters
        ----------
        image : Image
            RGB image.

        Returns
        -------
        _Page
            Input of :meth:`detect`.

        Raises
        ------
        InvalidInputError
            If one side is so much longer than the other that nothing would
            be left of the shorter one.
        """
        longer, shorter = max(image.shape[:2]), min(image.shape[:2])
        if int(shorter * min(1.0, self._canvas_size / longer)) == 0:
            raise InvalidInputError("The image is too narrow to read.")
        resized, ratio, _ = resize_aspect_ratio(image, self._canvas_size, interpolation=cv2.INTER_LINEAR, mag_ratio=1)
        pixels = np.ascontiguousarray(normalizeMeanVariance(resized).transpose(2, 0, 1), dtype=np.float32)
        gray = cast(npt.NDArray[np.uint8], cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
        return _Page(pixels, 1 / ratio, gray)


def create(
    langs: tuple[str, ...] = ("en",),
    *,
    device: str = "auto",
    model_dir: str | None = None,
    canvas_size: int = 2560,
    half: bool = False,
) -> EasyOcr:
    """Create the preset.

    Parameters
    ----------
    langs : tuple[str, ...]
        Language codes of EasyOCR.
    device : str
        PyTorch device; ``"auto"`` takes a GPU if there is one.
    model_dir : str | None
        Folder with the weights.
    canvas_size : int
        Pages with a longer side are shrunk to it for detection.
    half : bool
        Use 16-bit floats in both networks; meant for GPUs.

    Returns
    -------
    EasyOcr
        Model, not loaded.
    """
    return EasyOcr(langs, device=device, model_dir=model_dir, canvas_size=canvas_size, half=half)


def _unwrap(network: torch.nn.Module) -> torch.nn.Module:
    """Remove the ``DataParallel`` wrapper that EasyOCR adds on GPUs.

    It would spread each batch over all GPUs of the machine, while one service
    is meant to use one.

    Parameters
    ----------
    network : torch.nn.Module
        Network of a reader.

    Returns
    -------
    torch.nn.Module
        The network itself.
    """
    return network.module if isinstance(network, torch.nn.DataParallel) else network


def _cut_lines(page: _Page, maps: npt.NDArray[np.float32], params: OcrParams) -> list[_Line]:
    """Turn the detector's maps into lines of text.

    Parameters
    ----------
    page : _Page
        The page.
    maps : npt.NDArray[np.float32]
        Output of the detector.
    params : OcrParams
        Thresholds of the request.

    Returns
    -------
    list[_Line]
        Lines from top to bottom; empty for a page without text.
    """
    boxes, _, _ = getDetBoxes(
        maps[..., 0], maps[..., 1], params.text_threshold, params.link_threshold, params.low_text, False
    )
    scaled = adjustResultCoordinates(boxes, page.scale, page.scale)
    corners = [np.array(box).astype(np.int32).reshape(-1) for box in scaled]
    horizontal, tilted = group_text_box(
        corners, slope_ths=0.1, ycenter_ths=0.5, height_ths=0.5, width_ths=0.5, add_margin=0.1
    )
    horizontal = [box for box in horizontal if max(box[1] - box[0], box[3] - box[2]) > _MIN_BOX_SIDE]
    tilted = [box for box in tilted if np.ptp(np.asarray(box), axis=0).max() > _MIN_BOX_SIDE]
    lines: list[_Line] = []
    # One box at a time: for several, the padded width would be their maximum.
    for flat, free in [*(([box], []) for box in horizontal), *(([], [box]) for box in tilted)]:
        crops, width = get_image_list(flat, free, page.gray, model_height=_LINE_HEIGHT)
        lines += [_Line(np.asarray(polygon).tolist(), crop, int(width)) for polygon, crop in crops]
    return sorted(lines, key=lambda line: line.polygon[0][1])


def _normalize(line: _Line, *, enhance: bool = False) -> torch.Tensor:
    """Scale and pad a line for the recognizer.

    Parameters
    ----------
    line : _Line
        The line.
    enhance : bool
        Whether to stretch its contrast first.

    Returns
    -------
    torch.Tensor
        ``(1, height, width)``.
    """
    crop = adjust_contrast_grey(line.crop, target=_TARGET_CONTRAST) if enhance else line.crop
    collate = AlignCollate(imgH=_LINE_HEIGHT, imgW=line.width, keep_ratio_with_pad=True)
    return collate([PilImage.fromarray(crop)])[0]
