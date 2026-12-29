"""Presets on real weights, compared with the libraries they are built on.

Downloads about 100 MB on the first run::

    uv run --all-extras pytest -m integration
"""

# The results of ultralytics and easyocr are too loosely typed to check here.
# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportCallIssue=false
# pyright: reportReturnType=false, reportIndexIssue=false, reportGeneralTypeIssues=false

import asyncio
import io
from pathlib import Path

import cv2
import easyocr
import numpy as np
import pytest
import torch
import ultralytics
from PIL import Image as PilImage
from PIL import ImageDraw, ImageFont
from ultralytics import YOLO
from ultralytics.utils import ASSETS

from anybatch import BatchConfig, Engine, InvalidInputError, Model, Params
from anybatch.presets import easyocr as easyocr_preset
from anybatch.presets import yolo as yolo_preset

pytestmark = [pytest.mark.integration, pytest.mark.anyio]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def workdir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A shared folder for weights, which ultralytics downloads into the current one."""
    path = tmp_path_factory.getbasetemp().parent / "anybatch-weights"
    path.mkdir(exist_ok=True)
    monkeypatch.chdir(path)
    return path


async def run_together[InputT, ParamsT: Params](
    model: Model[InputT, ParamsT],
    inputs: list[bytes],
    params: list[dict[str, object]],
    stage: str,
    others: dict[str, BatchConfig] | None = None,
) -> list[dict[str, object]]:
    """Send every input as a request of its own, and check that they shared batches in a stage."""
    # Without the wait, two requests may get a batch each.
    limits = model.stages()[stage].config
    configs = {**(others or {}), stage: BatchConfig(limits.max_batch_size, max_wait_ms=200)}
    async with Engine(model, batch_configs=configs) as engine:
        records = [engine.new_request() for _ in inputs]
        results = await asyncio.gather(
            *(engine.infer_many([item], param, request=record)
              for item, param, record in zip(inputs, params, records, strict=True))
        )  # fmt: skip
    assert max(record.stages[stage].largest_batch for record in records if stage in record.stages) > 1
    return [result[0] for result in results]


@pytest.mark.parametrize("weights", ["yolo11n.pt", "yolo26n.pt", "yolo11n-seg.pt", "yolo26n-seg.pt"])
@pytest.mark.usefixtures("workdir")
async def test_yolo_matches_ultralytics(weights: str) -> None:
    images = [ASSETS / "bus.jpg", ASSETS / "zidane.jpg"]
    thresholds = [0.25, 0.6]
    cases = [(image, conf) for image in images for conf in thresholds] * 3
    model = yolo_preset.create(weights, device="cpu")
    outputs = await run_together(
        model,
        [image.read_bytes() for image, _ in cases],
        [{"conf": conf} for _, conf in cases],
        "forward",
    )
    reference = YOLO(weights)
    for (image, conf), output in zip(cases, outputs, strict=True):
        # retina_masks: older versions otherwise return masks of the size of the network's input.
        expected = reference.predict(
            PilImage.open(image), conf=conf, iou=0.7, device="cpu", retina_masks=True, verbose=False
        )[0]
        detections = output["detections"]
        assert isinstance(detections, list)
        assert expected.boxes is not None
        assert len(detections) == len(expected.boxes) > 0
        assert [found["label_id"] for found in detections] == expected.boxes.cls.int().tolist()
        np.testing.assert_allclose([found["score"] for found in detections], expected.boxes.conf, atol=1e-4)
        np.testing.assert_allclose([found["box"] for found in detections], expected.boxes.xyxy, atol=0.05)
        if expected.masks is not None:
            for found, mask in zip(detections, expected.masks.data.numpy(), strict=True):
                assert_outline_follows(found["mask"]["points"], mask.astype(np.uint8))


@pytest.mark.usefixtures("workdir")
async def test_yolo_works_with_any_number_of_candidates() -> None:
    # NMS in ultralytics takes exactly 6 candidates for the output of a model without NMS.
    thresholds = [round(0.02 * step, 2) for step in range(1, 48)]
    image = ASSETS / "bus.jpg"
    model = yolo_preset.create("yolo11n.pt", device="cpu")
    counts: list[int] = []
    suppress = model._suppress  # pyright: ignore[reportPrivateUsage]
    model._suppress = lambda raw, params: (  # pyright: ignore[reportPrivateUsage]
        counts.append(len(raw.candidates)) or suppress(raw, params)
    )
    outputs = await run_together(
        model, [image.read_bytes()] * len(thresholds), [{"conf": conf} for conf in thresholds], "forward"
    )
    assert 6 in counts
    reference = YOLO("yolo11n.pt")
    for conf, output in zip(thresholds, outputs, strict=True):
        expected = reference.predict(PilImage.open(image), conf=conf, iou=0.7, device="cpu", verbose=False)[0]
        assert expected.boxes is not None
        assert [found["label_id"] for found in output["detections"]] == expected.boxes.cls.int().tolist()


@pytest.mark.parametrize("weights", ["yolo11n.pt", "yolo26n.pt"])
@pytest.mark.usefixtures("workdir")
async def test_yolo_parameters_apply_to_their_own_request(weights: str) -> None:
    image = ASSETS / "bus.jpg"
    params: list[dict[str, object]] = [
        {"conf": 0.01},
        {"conf": 0.01, "iou": 0.2},
        {"conf": 0.01, "classes": [5, 0]},
        {"conf": 0.01, "classes": []},
        {"conf": 0.01, "max_det": 3},
        {"conf": 1.0},
    ]
    outputs = await run_together(
        yolo_preset.create(weights, device="cpu"), [image.read_bytes()] * len(params), params, "forward"
    )
    for options, output in zip(params, outputs, strict=True):
        # A new one each time: older versions keep the classes of the previous call.
        expected = YOLO(weights).predict(PilImage.open(image), device="cpu", verbose=False, **{"iou": 0.7, **options})[
            0
        ]
        assert expected.boxes is not None
        assert [found["label_id"] for found in output["detections"]] == expected.boxes.cls.int().tolist()
        found = np.array([found["box"] for found in output["detections"]]).reshape(-1, 4)
        np.testing.assert_allclose(found, expected.boxes.xyxy, atol=0.05)


@pytest.mark.usefixtures("workdir")
async def test_rle_masks_equal_those_of_ultralytics() -> None:
    image = ASSETS / "bus.jpg"
    model = yolo_preset.create("yolo11n-seg.pt", device="cpu")
    outputs = await run_together(model, [image.read_bytes()] * 2, [{"mask_format": "rle"}] * 2, "forward")
    expected = YOLO("yolo11n-seg.pt").predict(
        PilImage.open(image), device="cpu", iou=0.7, retina_masks=True, verbose=False
    )[0]
    detections = outputs[0]["detections"]
    assert expected.masks is not None
    assert len(detections) == len(expected.masks.data) > 0
    for found, reference in zip(detections, expected.masks.data.numpy(), strict=True):
        counts = found["mask"]["counts"]
        values = np.arange(len(counts)) % 2
        mask = np.repeat(values, counts).reshape(found["mask"]["size"], order="F")
        # Rounding of a score of exactly zero may flip single pixels.
        assert (mask != reference).sum() <= 0.001 * reference.sum()


def assert_outline_follows(polygons: list[np.ndarray], mask: np.ndarray) -> None:
    """Compare polygons with the exact mask, both with their holes filled.

    Edges may be off by 3 pixels, because outlines are traced at a lower
    resolution, and by 7 before ultralytics 8.4.105, which blurred the mask at
    the edges of its box. Fragments of a few pixels are lost for the same reason, so a
    small part of the mask may stay uncovered. ``masks.xy`` of ultralytics is
    no reference here: it joins the parts of an object by bridges.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline, exact = np.zeros_like(mask), np.zeros_like(mask)
    _ = cv2.fillPoly(outline, [np.round(polygon).astype(np.int32) for polygon in polygons], 1)
    _ = cv2.fillPoly(exact, contours, 1)
    version = tuple(int(part) for part in ultralytics.__version__.split("."))
    kernel = np.ones((7, 7) if version >= (8, 4, 105) else (15, 15), np.uint8)
    assert not np.any((outline == 1) & (cv2.dilate(exact, kernel) == 0))
    uncovered = np.count_nonzero((exact == 1) & (cv2.dilate(outline, kernel) == 0))
    assert uncovered <= 0.02 * np.count_nonzero(exact)


def page(lines: list[str], *, size: tuple[int, int] = (640, 400), tilt: float = 0, ink: int = 0) -> bytes:
    image = PilImage.new("L", size, 255)
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((30, 30 + index * 60), line, fill=ink, font=ImageFont.load_default(size=32))
    if tilt:
        image = image.rotate(tilt, fillcolor=255, resample=PilImage.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, "PNG")
    return buffer.getvalue()


# EasyOCR asks for pinned memory even without a GPU.
@pytest.mark.filterwarnings("ignore:'pin_memory'")
# As errors, these warnings would turn off the 8-bit numbers of EasyOCR, and the
# test would pass even if the preset used them.
@pytest.mark.filterwarnings("ignore:torch.ao.quantization is deprecated", "ignore:torch.quantize_per_tensor")
@pytest.mark.parametrize(
    ("half", "tolerance", "limits"),
    [(False, 1e-3, {}), (True, 0.02, {}), (False, 1e-3, {"detect": BatchConfig(4, max_wait_ms=200)})],
    ids=["32 bits", "16 bits", "pages in batches"],
)
async def test_easyocr_matches_readtext(
    tmp_path: Path, half: bool, tolerance: float, limits: dict[str, BatchConfig]
) -> None:
    pages = [
        page(["Invoice 2041", "Total: 1250.00", "Thank you for your order"]),
        page(["One line"]),
        page([]),
        page(["Tilted text line", "Second tilted line"], tilt=8),
        page(["Faint print on paper", "Total 17"], ink=235),
        page([f"Row {index} of a long page" for index in range(14)], size=(640, 900)),
    ] * 2
    model = easyocr_preset.create(("en",), device="cpu", half=half)
    outputs = await run_together(
        model,
        pages,
        [{}] * len(pages),
        "recognize",
        limits,
    )
    reader = easyocr.Reader(["en"], gpu=False, verbose=False, quantize=False)
    path = tmp_path / "page.png"
    for data, output in zip(pages, outputs, strict=True):
        _ = path.write_bytes(data)
        expected = sorted(reader.readtext(str(path)), key=lambda line: line[0][0][1])
        lines = output["lines"]
        assert isinstance(lines, list)
        assert [line["text"] for line in lines] == [text for _, text, _ in expected]
        np.testing.assert_allclose([line["score"] for line in lines], [score for *_, score in expected], atol=tolerance)
        for line, (polygon, *_) in zip(lines, expected, strict=True):
            np.testing.assert_allclose(line["polygon"], np.asarray(polygon, dtype=float))


@pytest.mark.usefixtures("workdir")
def test_unavailable_gpu_is_an_error_not_a_slow_cpu() -> None:
    with pytest.raises(ValueError, match="not available"):
        _ = yolo_preset.create("yolo11n.pt", device=f"cuda:{torch.cuda.device_count()}")


async def test_easyocr_refuses_an_image_without_a_second_side() -> None:
    buffer = io.BytesIO()
    PilImage.new("RGB", (3000, 1)).save(buffer, "PNG")
    async with Engine(easyocr_preset.create(("en",), device="cpu")) as engine:
        with pytest.raises(InvalidInputError, match="too narrow"):
            _ = await engine.infer(buffer.getvalue())
