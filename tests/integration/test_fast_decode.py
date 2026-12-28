"""``--fast-decode``: large JPEG files are decoded smaller, and the results stay close to those without it."""

# The results of the presets are too loosely typed to check here.
# pyright: reportArgumentType=false, reportIndexIssue=false, reportCallIssue=false, reportGeneralTypeIssues=false

import asyncio
import io
from collections.abc import Callable
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import timm
import torch
from PIL import Image as PilImage
from PIL import ImageDraw, ImageFont, ImageOps
from ultralytics.utils import ASSETS

from anybatch import Engine, Model
from anybatch.console.files import _draw_result  # pyright: ignore[reportPrivateUsage]
from anybatch.console.inputs import Item
from anybatch.console.session import Result, Session
from anybatch.inputs import ImageDecoder, full_size
from anybatch.presets import PresetError
from anybatch.presets import paddleocr as paddleocr_preset
from anybatch.presets import timm as timm_preset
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


def large_photo(name: str, *, orientation: int = 1, height: int = 3001) -> bytes:
    """A photo of an odd size that looks the same with any orientation."""
    photo = PilImage.open(ASSETS / name).convert("RGB")
    photo = photo.resize((round(photo.width * height / photo.height), height), PilImage.Resampling.BICUBIC)
    exif = PilImage.Exif()
    exif[0x0112] = orientation
    if orientation == 6:
        photo = photo.transpose(PilImage.Transpose.ROTATE_90)
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG", quality=92, exif=exif)
    return buffer.getvalue()


async def answers(
    model: Model, inputs: list[bytes], params: dict[str, object] | None = None
) -> tuple[list[dict[str, object]], list[tuple[int, ...]]]:
    """Send all inputs at once; also return the shapes of the decoded images."""
    shapes: list[tuple[int, ...]] = []
    async with Engine(model) as engine:
        for data in inputs:
            pixels = engine.parser.parse(data)
            assert isinstance(pixels, np.ndarray)
            shapes.append(pixels.shape)
        results = await asyncio.gather(*(engine.infer(data, params) for data in inputs))
    return [cast(dict[str, object], result.output) for result in results], shapes


@pytest.mark.parametrize(("weights", "kind"), [("yolo11n.pt", "box"), ("yolo11n-seg.pt", "mask")])
@pytest.mark.usefixtures("workdir")
async def test_yolo_finds_the_same_objects(weights: str, kind: str) -> None:
    photos = [large_photo("bus.jpg"), large_photo("bus.jpg", orientation=6), large_photo("zidane.jpg")]
    params: dict[str, object] = {"conf": 0.5}
    if kind == "mask":
        params["mask_format"] = "rle"
    expected, full = await answers(yolo_preset.create(weights, device="cpu"), photos, params)
    found, reduced = await answers(yolo_preset.create(weights, device="cpu", fast_decode=True), photos, params)
    assert all(small[0] < large[0] / 1.9 for small, large in zip(reduced, full, strict=True))
    for one, two in zip(expected, found, strict=True):
        assert (one["width"], one["height"]) == (two["width"], two["height"])
        # Unsure objects may appear and disappear, and those with close scores change places.
        sure = [item for item in one["detections"] if item["score"] > 0.6]
        assert sure
        for item in sure:
            same = [other for other in two["detections"] if other["label"] == item["label"]]
            other = min(same, key=lambda other: np.abs(np.subtract(other["box"], item["box"])).max())
            # An unclear edge may move; a wrong scale or padding would move all four.
            moved = np.abs(np.subtract(other["box"], item["box"]))
            assert np.sort(moved)[2] < 30 and moved.max() < 150
            assert other["score"] == pytest.approx(item["score"], abs=0.15)
            if kind == "mask":
                assert other["mask"]["size"] == item["mask"]["size"] == [one["height"], one["width"]]


@pytest.mark.usefixtures("workdir")
async def test_yolo_prepares_images_of_the_same_shape() -> None:
    model = yolo_preset.create("yolo11n.pt", device="cpu", fast_decode=True)
    assert isinstance(model, yolo_preset.YoloDetector)
    model.load()
    decoder = ImageDecoder(least_scale=model.least_image_scale)
    for size in ((2561, 1919), (2999, 2001), (4031, 2269), (3000, 11), (1300, 1299)):
        buffer = io.BytesIO()
        PilImage.new("RGB", size).save(buffer, "JPEG")
        shapes = [
            model._prepare(pixels, 0.5).pixels.shape  # pyright: ignore[reportPrivateUsage]
            for pixels in (ImageDecoder().decode(buffer.getvalue()), decoder.decode(buffer.getvalue()))
        ]
        assert shapes[0] == shapes[1]


@pytest.mark.usefixtures("workdir")
async def test_classifiers_give_the_same_class(tmp_path: Path) -> None:
    _ = torch.manual_seed(0)
    network = timm.create_model("resnet18", num_classes=3).eval()
    torch.save(network.state_dict(), tmp_path / "best.pth")

    def from_timm(fast: bool) -> Model:
        checkpoint = str(tmp_path / "best.pth")
        return timm_preset.create(
            "resnet18", checkpoint=checkpoint, labels=["a", "b", "c"], device="cpu", fast_decode=fast
        )

    def from_yolo(fast: bool) -> Model:
        return yolo_preset.create("yolo11n-cls.pt", device="cpu", fast_decode=fast)

    photos = [large_photo("bus.jpg"), large_photo("zidane.jpg")]
    creators: tuple[Callable[[bool], Model], ...] = (from_timm, from_yolo)
    for create in creators:
        expected, _ = await answers(create(False), photos)
        found, reduced = await answers(create(True), photos)
        assert all(min(shape[:2]) < 1000 for shape in reduced)
        for one, two in zip(expected, found, strict=True):
            assert one["label"] == two["label"]
            assert one["score"] == pytest.approx(two["score"], abs=0.1)


async def test_paddleocr_reads_the_same_text() -> None:
    page = PilImage.new("RGB", (3024, 4031), "white")
    lines = [f"Invoice {index} for the goods of order {index * 137}" for index in range(8)]
    for index, line in enumerate(lines):
        ImageDraw.Draw(page).text((200, 300 + 400 * index), line, "black", ImageFont.load_default(36 + 8 * index))
    buffer = io.BytesIO()
    page.save(buffer, "JPEG", quality=90)
    (expected,), _ = await answers(paddleocr_preset.create("en", device="cpu"), [buffer.getvalue()])
    (found,), reduced = await answers(
        paddleocr_preset.create("en", device="cpu", fast_decode=True), [buffer.getvalue()]
    )
    assert reduced == [(2016, 1512, 3)]
    assert found["text"] == expected["text"] == "\n".join(lines)
    for one, two in zip(expected["lines"], found["lines"], strict=True):
        np.testing.assert_allclose(one["polygon"], two["polygon"], atol=12)


@pytest.mark.usefixtures("workdir")
async def test_console_draws_on_the_full_photo(tmp_path: Path) -> None:
    path = tmp_path / "photo.jpg"
    _ = path.write_bytes(large_photo("bus.jpg"))
    async with Engine(yolo_preset.create("yolo11n.pt", device="cpu", fast_decode=True)) as engine:
        output = (await engine.infer(path.read_bytes())).output
        picture = _draw_result(
            Session(engine, "yolo"), Result(0, Item(path=path, is_file=True), cast(dict[str, object], output))
        )
    assert picture is not None
    assert picture.height == 3001


@pytest.mark.parametrize("reduction", [2, 4, 8])
@pytest.mark.parametrize("options", [{"subsampling": 0}, {"subsampling": 2}, {"progressive": True}], ids=str)
def test_reduced_pixels_are_those_of_pillow(reduction: int, options: dict[str, object]) -> None:
    buffer = io.BytesIO()
    PilImage.open(ASSETS / "bus.jpg").crop((0, 0, 405, 539)).save(buffer, "JPEG", **options)
    pixels = ImageDecoder(least_scale=lambda height, width: 1 / reduction).decode(buffer.getvalue())
    image = PilImage.open(buffer)
    _ = image.draft("RGB", (405 // reduction, 539 // reduction))
    np.testing.assert_array_equal(pixels, np.array(ImageOps.exif_transpose(image)))
    assert full_size(pixels) == (539, 405)


@pytest.mark.parametrize(("margin", "height"), [(0.5, 376), (1, 751), (2, 1501), (2.7, 1501), (3, 3001)])
@pytest.mark.usefixtures("workdir")
async def test_margin_decides_how_small_a_photo_gets(margin: float, height: int) -> None:
    photo = large_photo("zidane.jpg", height=3001)
    model = yolo_preset.create("yolo11n.pt", device="cpu", imgsz=960, fast_decode=True, decode_margin=margin)
    (output,), shapes = await answers(model, [photo])
    assert shapes[0][0] == height
    assert output["height"] == 3001
    boxes = [found["box"] for found in cast(list[dict[str, list[float]]], output["detections"])]
    assert max(box[3] for box in boxes) > 2900


@pytest.mark.parametrize("name", ["yolo", "timm", "paddleocr"])
def test_wrong_margin_is_refused(name: str) -> None:
    create, options = {
        "yolo": (yolo_preset.create, {"weights": "yolo11n.pt"}),
        "timm": (timm_preset.create, {"weights": "resnet18"}),
        "paddleocr": (paddleocr_preset.create, {}),
    }[name]
    with pytest.raises(PresetError, match="without --fast-decode"):
        _ = create(**options, decode_margin=2)
    with pytest.raises(PresetError, match="must be positive"):
        _ = create(**options, fast_decode=True, decode_margin=0)
