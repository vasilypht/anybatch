"""PaddleOCR models (PP-OCR) in three batched stages, on ONNX Runtime.

::

    page ── resize ──> detect ── boxes, crops ──> orient ── turn ──> recognize ── text
            CPU pool   model     CPU pool         model              model

The networks were trained by PaddlePaddle. The package ``rapidocr`` converts
them to ONNX and prepares their inputs, so PaddlePaddle is not needed.

By default every stage takes one item at a time: ONNX Runtime was slower with
batches on a GPU, and no faster on a CPU. With ``--max-batch-size``, the lines
of all pages in flight share batches.

The recognizer needs lines of equal width. ``RapidOCR`` pads a line to the
widest of its neighbors, so its score depends on them. Here the width is
rounded up to a fixed step instead: a line gets the same result in any batch.
"""

import math
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast, override

import cv2
import numpy as np
import numpy.typing as npt
import onnxruntime as ort
from pydantic import Field
from rapidocr.ch_ppocr_cls import TextClassifier
from rapidocr.ch_ppocr_det import TextDetector
from rapidocr.ch_ppocr_det.utils import DBPostProcess, DetPreProcess
from rapidocr.ch_ppocr_rec import TextRecognizer
from rapidocr.inference_engine.base import InferSession
from rapidocr.main import DEFAULT_CFG_PATH
from rapidocr.utils.log import logger as rapidocr_logger
from rapidocr.utils.model_resolver import list_supported_langs
from rapidocr.utils.parse_parameters import ParseParams
from rapidocr.utils.process_img import (
    ResizeImgError,
    apply_vertical_padding,
    get_rotate_crop_image,
    map_boxes_to_original,
    resize_image_within_bounds,
)
from rapidocr.utils.typings import EngineType, ModelType, OCRVersion, TaskType
from rapidocr.utils.utils import reorder_bidi_for_display

from anybatch.errors import InvalidInputError
from anybatch.inputs import Image, full_size
from anybatch.model import Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.decoding import pick_margin
from anybatch.presets.onnx_session import check_gpu, pick_gpu, warn_if_gpu_lost

if TYPE_CHECKING:
    from omegaconf import DictConfig

# Of 120 drawn lines, a step of 160 left 6 different widths instead of 80. The
# text changed in one line, the same one that RapidOCR's own padding changes.
# Of 12 drawn Russian pages, 4 differ from RapidOCR in a few characters; 3 differ
# between RapidOCR with its default batch of lines and with one line at a time.
_WIDTH_STEP = 160

# Codes of languages by the name of the model that reads them.
_ALIASES = {"ru": "eslav", "uk": "eslav", "be": "eslav"}


class OcrParams(Params):
    """Parameters of a text recognition request.

    Attributes
    ----------
    min_score : float
        Lowest score of a line to return.
    box_thresh : float
        How sure the detector must be that a region is text.
    unclip_ratio : float
        How far to extend the regions that the detector finds.
    """

    min_score: float = Field(0.5, ge=0, le=1, description="Lowest score of a line to return.")
    box_thresh: float = Field(0.5, ge=0, le=1, description="Confidence that a region is text.")
    unclip_ratio: float = Field(1.6, ge=1, le=5, description="Larger values give larger boxes.")


@dataclass(frozen=True, slots=True, eq=False)
class _Page:
    """A page ready for the detector.

    Attributes
    ----------
    pixels : npt.NDArray[np.float32]
        Resized and normalized, ``(3, height, width)``.
    image : npt.NDArray[np.uint8]
        BGR page that boxes refer to, for cutting out lines.
    changes : dict[str, object]
        Resizing and padding of `image`, as rapidocr records them.
    """

    pixels: npt.NDArray[np.float32]
    image: npt.NDArray[np.uint8]
    changes: dict[str, object]


@dataclass(frozen=True, slots=True, eq=False)
class _Lines:
    """Lines cut out of a page, in reading order.

    Attributes
    ----------
    polygons : list[list[list[float]]]
        Corners on the original page, clockwise from the top left.
    crops : list[npt.NDArray[np.uint8]]
        BGR pixels, straightened.
    """

    polygons: list[list[list[float]]]
    crops: list[npt.NDArray[np.uint8]]


class _Network(Protocol):
    """A network in rapidocr, which types it for all the runtimes it supports."""

    session: ort.InferenceSession

    def __call__(self, inputs: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Run a batch.

        Parameters
        ----------
        inputs : npt.NDArray[np.float32]
            Batch axis first.

        Returns
        -------
        npt.NDArray[np.float32]
            The only output, batch axis first.
        """
        ...


def _shape(pixels: npt.NDArray[np.float32]) -> tuple[int, ...]:
    """Group inputs that fit into one array.

    Parameters
    ----------
    pixels : npt.NDArray[np.float32]
        Prepared page or line.

    Returns
    -------
    tuple[int, ...]
        Its shape.
    """
    return pixels.shape


class PaddleOcr(Model[Image, OcrParams]):
    """Text detection and recognition with PP-OCR.

    Parameters
    ----------
    config : DictConfig
        Settings of rapidocr; the engines are not created yet.
    device : str
        ``"cpu"``, ``"cuda"``, ``"cuda:1"``, or ``"auto"``.
    is_rtl : bool
        Whether the language is written from right to left.
    decode_margin : float | None
        Decode large JPEG files at a reduced size that leaves at least this
        many times more pixels per side than the models see. ``None`` for the full size.
    """

    task = "ocr"

    def __init__(self, config: "DictConfig", *, device: str, is_rtl: bool, decode_margin: float | None = None) -> None:
        self._config: DictConfig = config
        self._device: str = device
        self._is_rtl: bool = is_rtl
        self._decode_margin: float | None = decode_margin

    @override
    def load(self) -> None:
        """Download the weights if needed and load the three networks."""
        for part in (self._config.Det, self._config.Cls, self._config.Rec):
            part.engine_cfg = self._config.EngineConfig.onnxruntime
            part.model_root_dir = self._config.Global.model_root_dir
        self._config.Rec.font_path = None
        self._detector: TextDetector = TextDetector(self._config.Det)
        # Every version of rapidocr has its own way to get this from the detector.
        settings = self._config.Det
        self._normalize: DetPreProcess = DetPreProcess(
            settings.limit_side_len, settings.limit_type, settings.mean, settings.std
        )
        self._classifier: TextClassifier = TextClassifier(self._config.Cls)
        self._recognizer: TextRecognizer = TextRecognizer(self._config.Rec)
        # rapidocr types them for every runtime; the settings choose ONNX Runtime.
        self._detect: _Network = cast(_Network, self._detector.session)
        self._orient: _Network = cast(_Network, self._classifier.session)
        self._recognize: _Network = cast(_Network, self._recognizer.session)
        for network in (self._detect, self._orient, self._recognize):
            check_gpu(network.session, self._device)
        warn_if_gpu_lost(self._detect.session, self._device)
        blank = np.zeros((3, 64, 64), dtype=np.float32)
        _ = self.detect.direct([blank])
        _ = self.orient.direct([np.zeros(self._classifier.cls_image_shape, dtype=np.float32)])
        _ = self.recognize.direct([self._prepare_line(np.zeros((48, 320, 3), dtype=np.uint8))])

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
        return (
            1.0
            if self._decode_margin is None
            else self._decode_margin * self._config.Global.max_side_len / max(height, width)
        )

    @batched(max_batch_size=1, max_wait_ms=0, key=_shape)
    def detect(self, pages: list[npt.NDArray[np.float32]]) -> list[npt.NDArray[np.float32]]:
        """Find text on pages of one shape.

        Parameters
        ----------
        pages : list[npt.NDArray[np.float32]]
            Prepared pages.

        Returns
        -------
        list[npt.NDArray[np.float32]]
            For each page, the probability of text in every pixel,
            ``(1, height, width)``.
        """
        return list(self._detect(np.stack(pages)))

    @batched(max_batch_size=1, max_wait_ms=0)
    def orient(self, lines: list[npt.NDArray[np.float32]]) -> list[bool]:
        """Tell which lines are upside down.

        Parameters
        ----------
        lines : list[npt.NDArray[np.float32]]
            Prepared lines; all have the size of the network's input.

        Returns
        -------
        list[bool]
            Whether to turn each line by 180 degrees.
        """
        results = self._classifier.postprocess_op(self._orient(np.stack(lines)))
        return ["180" in label and score > self._classifier.cls_thresh for label, score in results]

    @batched(max_batch_size=1, max_wait_ms=0, key=_shape)
    def recognize(
        self, lines: list[npt.NDArray[np.float32]]
    ) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]]:
        """Read lines of one padded width.

        Parameters
        ----------
        lines : list[npt.NDArray[np.float32]]
            Prepared lines.

        Returns
        -------
        list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]]
            For each line, the best character at every step and its
            probability.
        """
        probabilities = self._recognize(np.stack(lines))
        return list(zip(probabilities.argmax(axis=-1), probabilities.max(axis=-1), strict=True))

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
        found = await self.offload(self._cut_lines, page, await self.detect(page.pixels), full_size(item), params)
        directions = await self.orient.map(
            await self.offload(lambda: [self._classifier.resize_norm_img(crop) for crop in found.crops])
        )
        prepared = await self.offload(
            lambda: [
                self._prepare_line(_turn(crop) if is_flipped else crop)
                for crop, is_flipped in zip(found.crops, directions, strict=True)
            ]
        )
        readings = self._decode(await self.recognize.map(prepared))
        lines = [
            {"text": text, "score": score, "polygon": polygon}
            for polygon, (text, score) in zip(found.polygons, readings, strict=True)
            if text.strip() and score >= params.min_score
        ]
        return {"text": "\n".join(str(line["text"]) for line in lines), "lines": lines}

    def _prepare(self, image: Image) -> _Page:
        """Resize and normalize a page for the detector.

        Parameters
        ----------
        image : Image
            RGB image.

        Returns
        -------
        _Page
            Input of :meth:`detect`, and what is needed after it.

        Raises
        ------
        InvalidInputError
            If one side is so much longer than the other that nothing would
            be left of the shorter one.
        """
        limits = self._config.Global
        try:
            resized, _, _ = resize_image_within_bounds(
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR), limits.min_side_len, limits.max_side_len
            )
        except ResizeImgError as exc:
            raise InvalidInputError("The image is too narrow to read.") from exc
        # Not the ratios of rapidocr: they refer to `image`, which may be a reduced one.
        height, width = full_size(image)
        ratios = {"ratio_h": height / resized.shape[0], "ratio_w": width / resized.shape[1]}
        changes: dict[str, object] = {"preprocess": ratios}
        padded, changes = apply_vertical_padding(resized, changes, limits.width_height_ratio, limits.min_height)
        pixels = self._normalize(padded)
        if pixels is None:
            raise InvalidInputError("The image is too narrow to read.")
        return _Page(pixels[0], cast(npt.NDArray[np.uint8], padded), changes)

    def _cut_lines(
        self, page: _Page, probabilities: npt.NDArray[np.float32], original: tuple[int, int], params: OcrParams
    ) -> _Lines:
        """Turn the detector's map into lines of text.

        Parameters
        ----------
        page : _Page
            The page.
        probabilities : npt.NDArray[np.float32]
            Output of the detector.
        original : tuple[int, int]
            Height and width of the page as it was sent.
        params : OcrParams
            Thresholds of the request.

        Returns
        -------
        _Lines
            Lines from top to bottom; empty for a page without text.
        """
        settings = self._config.Det
        # The detector has one of its own, but requests differ in thresholds.
        find_boxes = DBPostProcess(
            thresh=settings.thresh,
            box_thresh=params.box_thresh,
            max_candidates=settings.max_candidates,
            unclip_ratio=params.unclip_ratio,
            score_mode=settings.score_mode,
            use_dilation=settings.use_dilation,
        )
        height, width = page.image.shape[:2]
        boxes, _ = find_boxes(probabilities[None], (height, width))
        if not len(boxes):
            return _Lines([], [])
        boxes = self._detector.sorted_boxes(boxes)
        # A copy: rapidocr rounds the corners in place.
        crops = [get_rotate_crop_image(page.image, box.copy()) for box in boxes]
        polygons = map_boxes_to_original(boxes, page.changes, *original)
        return _Lines(polygons.astype(float).round(1).tolist(), cast(list[npt.NDArray[np.uint8]], crops))

    def _prepare_line(self, crop: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        """Scale and pad a line for the recognizer.

        Parameters
        ----------
        crop : npt.NDArray[np.uint8]
            BGR pixels.

        Returns
        -------
        npt.NDArray[np.float32]
            ``(3, 48, width)``, where the width is a multiple of the step.
        """
        _, height, least_width = self._recognizer.rec_image_shape
        width = max(least_width, math.ceil(height * crop.shape[1] / crop.shape[0]))
        width = math.ceil(width / _WIDTH_STEP) * _WIDTH_STEP
        # The ratio is multiplied by the height and cut to an integer again.
        return self._recognizer.resize_norm_img(crop, (width + 0.5) / height)

    def _decode(self, readings: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]]) -> list[tuple[str, float]]:
        """Turn the recognizer's output into text.

        Parameters
        ----------
        readings : list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float32]]]
            Characters and probabilities by step.

        Returns
        -------
        list[tuple[str, float]]
            Text and mean probability of each line.
        """
        decode = self._recognizer.postprocess_op.decode
        decoded = [
            cast(list[tuple[str, float]], decode(characters[None], scores[None], remove_duplicate=True)[0])[0]
            for characters, scores in readings
        ]
        if not (self._is_rtl and decoded):
            return decoded
        texts = cast(tuple[str, ...], reorder_bidi_for_display(tuple(text for text, _ in decoded)))
        return [(text, score) for text, (_, score) in zip(texts, decoded, strict=True)]


def create(
    lang: str = "en",
    *,
    size: Literal["tiny", "small", "medium"] = "small",
    device: str = "auto",
    model_dir: str | None = None,
    fast_decode: bool = False,
    decode_margin: float | None = None,
) -> PaddleOcr:
    """Create the preset.

    Parameters
    ----------
    lang : str
        Language of the pages, such as ``"en"``, ``"de"``, ``"ch"``, or
        ``"ru"``. One model reads several: that of ``"ru"`` knows Ukrainian,
        Belarusian, and English too.
    size : Literal["tiny", "small", "medium"]
        Size of the networks. Languages outside PP-OCRv6, such as Russian,
        have a single recognizer; the size then concerns only the detector.
    device : str
        ``"cpu"``, ``"cuda"``, or ``"cuda:1"``; ``"auto"`` takes a GPU if ONNX
        Runtime can use one.
    model_dir : str | None
        Folder with the weights; missing ones are downloaded there. By default
        see :func:`_default_folder`.
    fast_decode : bool
        Decode large JPEG files at a reduced size. Results change slightly.
    decode_margin : float | None
        With `fast_decode`, how many times more pixels per side to leave than
        the models see, 2000. By default 1.

    Returns
    -------
    PaddleOcr
        Model, not loaded.

    Raises
    ------
    PresetError
        If there is no model for the language, or the device is not available,
        or `decode_margin` does not fit.
    """
    margin = pick_margin(fast_decode, decode_margin, default=1.0)
    gpu = pick_gpu(device)
    # rapidocr prints through a handler of its own, which would break the JSON
    # log. Its warnings now take the same path as all others.
    rapidocr_logger.handlers.clear()
    rapidocr_logger.propagate = True
    rapidocr_logger.setLevel("WARNING")
    model = _ALIASES.get(lang, lang)
    version, recognizer_size = _find_recognizer(model, ModelType(size))
    settings: dict[str, object] = {
        "Det.model_type": ModelType(size),
        "Rec.ocr_version": version,
        "Rec.model_type": recognizer_size,
        "Rec.lang_type": model,
        "EngineConfig.onnxruntime.use_cuda": gpu is not None,
        "EngineConfig.onnxruntime.cuda_ep_cfg.device_id": gpu or 0,
    }
    # Not RapidOCR(params=...).cfg: before version 3.10 it loads the networks at once.
    config = ParseParams.update_batch(ParseParams.load(DEFAULT_CFG_PATH), settings)
    config.Global.model_root_dir = model_dir or _default_folder()
    return PaddleOcr(config, device=device, is_rtl=model == "arabic", decode_margin=margin)


def _default_folder() -> Path:
    """Choose a folder for the weights that can be written to.

    The package rapidocr contains the small PP-OCRv6 and downloads other
    weights next to it. In a container, or if an administrator installed the
    package, the server may not write there.

    Returns
    -------
    Path
        The folder of the package, or one in the home directory with a copy of
        the weights that come with the package.
    """
    bundled = DEFAULT_CFG_PATH.parent / "models"
    if os.access(bundled, os.W_OK):
        return bundled
    folder = Path.home() / ".cache" / "anybatch" / "paddleocr"
    folder.mkdir(parents=True, exist_ok=True)
    for weights in bundled.glob("*.onnx"):
        if not (folder / weights.name).exists():
            _ = shutil.copyfile(weights, folder / weights.name)
    return folder


def _find_recognizer(model: str, size: ModelType) -> tuple[OCRVersion, ModelType]:
    """Find the newest recognizer for a language.

    Parameters
    ----------
    model : str
        Language, or a group of them such as ``"eslav"``.
    size : ModelType
        Preferred size.

    Returns
    -------
    tuple[OCRVersion, ModelType]
        Version of PP-OCR, and the size available in it.

    Raises
    ------
    PresetError
        If no version knows the language.
    """
    known: set[str] = set(_ALIASES)
    for version, available in (
        (OCRVersion.PPOCRV6, size),
        (OCRVersion.PPOCRV5, ModelType.MOBILE),
        (OCRVersion.PPOCRV4, ModelType.MOBILE),
    ):
        languages = list_supported_langs(TaskType.REC, version, available) or _list_file_languages(version, available)
        if model in languages:
            return version, available
        known.update(languages)
    raise PresetError(f"PaddleOCR has no model for the language {model!r}. Known: {', '.join(sorted(known))}.")


def _list_file_languages(version: OCRVersion, size: ModelType) -> list[str]:
    """List the languages of the recognizers of a version by the names of their files.

    Before version 3.10, rapidocr lists only those of PP-OCRv6. In the older
    ones, each file is named after its only language.

    Parameters
    ----------
    version : OCRVersion
        Version of PP-OCR.
    size : ModelType
        Size of the recognizer.

    Returns
    -------
    list[str]
        Languages, such as ``"eslav"``.
    """
    models = cast(Mapping[str, Mapping[str, Mapping[str, Mapping[str, object]]]], InferSession.model_info)
    files = models[EngineType.ONNXRUNTIME.value][version.value][TaskType.REC.value]
    return [name.split("_PP-OCR")[0] for name in files if name.endswith(f"_rec_{size.value}")]


def _turn(crop: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Turn a line by 180 degrees.

    Parameters
    ----------
    crop : npt.NDArray[np.uint8]
        Its pixels.

    Returns
    -------
    npt.NDArray[np.uint8]
        Turned pixels.
    """
    return cast(npt.NDArray[np.uint8], cv2.rotate(crop, cv2.ROTATE_180))
