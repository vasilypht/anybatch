"""PaddleOCR models, compared with ``RapidOCR``, which reads one page at a time.

Uses the PP-OCRv6 weights that come inside the package. Only the Russian test
downloads a model, of about 8 MB.
"""

# rapidocr is too loosely typed to check here.
# pyright: reportArgumentType=false, reportIndexIssue=false, reportAttributeAccessIssue=false
# pyright: reportCallIssue=false

import asyncio
import importlib.metadata
import io
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image as PilImage
from PIL import ImageDraw, ImageFont
from rapidocr import ModelType, OCRVersion, RapidOCR

from anybatch import BatchConfig, Engine, InvalidInputError
from anybatch.presets import PresetError
from anybatch.presets import paddleocr as paddleocr_preset

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

# The preset takes one item at a time by default; results must not change with batches.
BATCHES = {"detect": BatchConfig(4, 5), "orient": BatchConfig(64, 5), "recognize": BatchConfig(32, 5)}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def page(
    lines: list[str], *, size: tuple[int, int] = (640, 400), tilt: float = 0, ink: int = 0, turned: bool = False
) -> PilImage.Image:
    image = PilImage.new("L", size, 255)
    draw = ImageDraw.Draw(image)
    for index, line in enumerate(lines):
        draw.text((30, 30 + index * 60), line, fill=ink, font=ImageFont.load_default(size=32))
    if tilt:
        image = image.rotate(tilt, fillcolor=255, resample=PilImage.Resampling.BICUBIC)
    return (image.rotate(180) if turned else image).convert("RGB")


def encode(image: PilImage.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


async def test_matches_rapidocr() -> None:
    # Before 3.10, rapidocr misses that a long line is upside down. It then reads
    # nonsense, which changes with the padding.
    version = tuple(int(part) for part in importlib.metadata.version("rapidocr").split(".")[:2])
    upside_down = "This page is upside down" if version >= (3, 10) else "Total 9"
    long_line = "A long line about the delivery of goods to the warehouse, order 2041"
    pages = [
        page(["Invoice 2041", "Total: 1250.00", "Thank you for your order"]),
        page([]),
        page(["Tilted text line", "Second tilted line"], tilt=8),
        page(["Faint print on paper", "Total 17"], ink=200),
        page([upside_down, "Invoice 77"], turned=True),
        page([f"Row {index} of a long page" for index in range(14)], size=(640, 900)),
        page([long_line, "Short"], size=(1200, 200)),
        page(["A very wide strip"], size=(1200, 90)),
        page(["Shrunk before detection"], size=(2600, 1300)),
    ]
    async with Engine(paddleocr_preset.create("en", device="cpu"), batch_configs=BATCHES) as engine:
        records = [engine.new_request() for _ in pages * 2]
        results = await asyncio.gather(
            *(
                engine.infer_many([encode(item)], request=record)
                for item, record in zip(pages * 2, records, strict=True)
            )
        )
    for stage in ("detect", "orient", "recognize"):
        assert max(record.stages[stage].largest_batch for record in records if stage in record.stages) > 1
    reference = RapidOCR(params={"Rec.lang_type": "en", "Global.log_level": "error"})
    for item, (output,) in zip(pages * 2, results, strict=True):
        expected = reference(cv2.cvtColor(np.asarray(item), cv2.COLOR_RGB2BGR))
        lines = output["lines"]
        assert [line["text"] for line in lines] == list(expected.txts or ())
        if lines:
            # RapidOCR pads a line to the widest of its neighbors, which moves its score.
            np.testing.assert_allclose([line["score"] for line in lines], expected.scores, atol=0.05)
            np.testing.assert_allclose([line["polygon"] for line in lines], expected.boxes, atol=0.051)


@pytest.mark.skipif(not hasattr(cv2, "FontFace"), reason="needs the font of OpenCV 5")
async def test_reads_russian_like_rapidocr() -> None:
    pages = [["Счёт на оплату", "Товар доставлен на склад"], ["Подпись ответственного лица", "Invoice 2041"]]
    images = [np.full((200, 640, 3), 255, np.uint8) for _ in pages]
    for image, lines in zip(images, pages, strict=True):
        for index, line in enumerate(lines):
            # Unlike the font of Pillow, the one inside OpenCV 5 has Cyrillic letters.
            _ = cv2.putText(image, line, (30, 60 + index * 70), (0, 0, 0), cv2.FontFace("sans"), 30)
    async with Engine(paddleocr_preset.create("ru", device="cpu")) as engine:
        outputs = await engine.infer_many([encode(PilImage.fromarray(image)) for image in images])
    reference = RapidOCR(
        params={
            "Rec.lang_type": "eslav",
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Global.log_level": "error",
        }
    )
    for image, lines, output in zip(images, pages, outputs, strict=True):
        expected = reference(image)
        assert [line["text"] for line in output["lines"]] == list(expected.txts) == lines


async def test_line_does_not_depend_on_its_batch() -> None:
    first, second = page(["Invoice 2041", "Total: 1250.00"]), page(["Thank you for your order", "Row 5"])
    async with Engine(paddleocr_preset.create(device="cpu"), batch_configs=BATCHES) as engine:
        alone = await engine.infer(encode(first))
        together = await engine.infer_many([encode(image) for image in (second, first, second)])
    np.testing.assert_equal(together[1]["lines"], alone.output["lines"])


async def test_parameters_apply_to_their_own_request() -> None:
    data = encode(page(["Invoice 2041", "Total: 1250.00"]))
    async with Engine(paddleocr_preset.create(device="cpu")) as engine:
        normal, larger, strict = await asyncio.gather(
            engine.infer(data), engine.infer(data, {"unclip_ratio": 2.5}), engine.infer(data, {"min_score": 1.0})
        )
        with pytest.raises(InvalidInputError, match="too narrow"):
            _ = await engine.infer(encode(PilImage.new("RGB", (9000, 2))))
    heights = [np.ptp(np.asarray(result.output["lines"][0]["polygon"])[:, 1]) for result in (normal, larger)]
    assert heights[1] > heights[0]
    assert strict.output == {"text": "", "lines": []}


def test_russian_has_a_model_of_its_own() -> None:
    config = paddleocr_preset.create("ru", device="cpu")._config  # pyright: ignore[reportPrivateUsage]
    assert (config.Rec.lang_type, config.Rec.ocr_version.value) == ("eslav", "PP-OCRv5")


def test_unknown_language_and_device_are_explained() -> None:
    with pytest.raises(PresetError, match=r"no model for the language 'xx'. Known: .*ru"):
        _ = paddleocr_preset.create("xx")
    with pytest.raises(PresetError, match="Unknown device"):
        _ = paddleocr_preset.create(device="gpu")


def test_weights_go_to_the_home_directory_if_the_package_is_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    with monkeypatch.context() as patch:
        patch.setattr(os, "access", lambda *_: False)
        model = paddleocr_preset.create(device="cpu")
    model.load()
    folder = tmp_path / ".cache" / "anybatch" / "paddleocr"
    assert model._config.Global.model_root_dir == folder  # pyright: ignore[reportPrivateUsage]
    assert any(folder.glob("*rec_small.onnx"))
