"""What clients may send and how it reaches the model."""

import base64
import importlib
import io
from collections.abc import Generator
from types import ModuleType

import numpy as np
import pytest
from PIL import Image as PilImage
from structlog.testing import capture_logs

from anybatch import Engine, Image, InvalidInputError, Model, batched
from anybatch.inputs import DecodedFile, ImageDecoder, ImageFileDecoder, _find_opencv, build_parser, full_size  # pyright: ignore[reportPrivateUsage]


def image_file(image: PilImage.Image, file_format: str = "PNG", **options: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, file_format, **options)
    return buffer.getvalue()


def test_image_is_read_from_bytes_base64_and_data_url() -> None:
    data = image_file(PilImage.new("RGB", (4, 2), (255, 0, 0)))
    encoded = base64.b64encode(data).decode()
    parse = build_parser(Image).parse
    for raw in (data, encoded, f"data:image/png;base64,{encoded}"):
        pixels = parse(raw)
        assert isinstance(pixels, np.ndarray)
        assert pixels.shape == (2, 4, 3)
        assert pixels[0, 0].tolist() == [255, 0, 0]


def test_image_file_sent_as_base64_keeps_its_bytes() -> None:
    data = image_file(PilImage.new("RGB", (4, 2)))
    decoded = ImageFileDecoder().decode(base64.b64encode(data).decode())
    assert isinstance(decoded, DecodedFile)
    assert decoded.data == data


def test_exif_rotation_is_applied() -> None:
    exif = PilImage.Exif()
    exif[0x0112] = 6  # rotate by 90 degrees to display
    data = image_file(PilImage.new("RGB", (40, 20)), "JPEG", exif=exif)
    pixels = ImageDecoder().decode(data)
    assert isinstance(pixels, np.ndarray)
    assert pixels.shape == (40, 20, 3)


def test_16_bit_image_is_scaled_not_clipped() -> None:
    gray = PilImage.fromarray(np.full((2, 2), 0x8000, dtype=np.uint16))
    pixels = ImageDecoder().decode(image_file(gray))
    assert isinstance(pixels, np.ndarray)
    assert pixels[0, 0].tolist() == [128, 128, 128]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"not an image", "not a readable image"),
        ("%%%", "not valid base64"),
        ("https://example.com/cat.png", "URLs are not supported"),
        (17, "Expected a base64 string"),
    ],
)
def test_unreadable_image_is_rejected(raw: object, message: str) -> None:
    with pytest.raises(InvalidInputError, match=message):
        _ = ImageDecoder().decode(raw)


def test_truncated_image_is_rejected() -> None:
    noise = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    data = image_file(PilImage.fromarray(noise), "JPEG")
    with pytest.raises(InvalidInputError, match="not a readable image"):
        _ = ImageDecoder().decode(data[: len(data) // 2])


def test_image_with_too_many_pixels_is_rejected() -> None:
    data = image_file(PilImage.new("1", (100, 100)))
    with pytest.raises(InvalidInputError, match="10000 pixels; the limit is 9999"):
        _ = ImageDecoder(max_pixels=9999).decode(data)


@pytest.mark.parametrize(
    ("input_type", "value", "expected"),
    [
        (str, "a", ["a"]),
        (str, ["a", "b"], ["a", "b"]),
        (list[float], [1, 2], [[1, 2]]),
        (list[float], [[1, 2], [3, 4]], [[1, 2], [3, 4]]),
        (dict[str, int], {"a": 1}, [{"a": 1}]),
        (object, [1, 2], [1, 2]),
        (list[float] | dict[str, float], [1, 2], [[1, 2]]),
        (list[float] | dict[str, float], [[1, 2], [3, 4]], [[1, 2], [3, 4]]),
        (list[float] | dict[str, float], {"a": 1}, [{"a": 1}]),
        (list[float] | dict[str, float], [{"a": 1}, {"a": 2}], [{"a": 1}, {"a": 2}]),
        (list[dict[str, float]], [{"a": 1}, {"a": 2}], [[{"a": 1}, {"a": 2}]]),
        (Image, "aGk=", ["aGk="]),
        (str, [], []),
    ],
)
def test_input_field_holds_one_input_or_several(input_type: object, value: object, expected: list[object]) -> None:
    assert build_parser(input_type).format.split(value) == expected


def test_wrong_type_is_explained_without_quoting_the_value() -> None:
    with pytest.raises(InvalidInputError, match="valid number") as caught:
        _ = build_parser(list[float]).parse([1, "secret"])
    assert "secret" not in str(caught.value)


@pytest.fixture
def no_opencv(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Make the import of OpenCV fail as it does in an image without libGL."""
    real_import = importlib.import_module

    def import_module(name: str, package: str | None = None) -> ModuleType:
        if name == "cv2":
            raise ImportError("libGL.so.1: cannot open shared object file")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", import_module)
    _find_opencv.cache_clear()
    yield
    _find_opencv.cache_clear()


@pytest.mark.usefixtures("no_opencv")
def test_jpeg_is_read_without_opencv() -> None:
    pixels = ImageDecoder().decode(image_file(PilImage.new("RGB", (40, 20), (255, 0, 0)), "JPEG"))
    assert isinstance(pixels, np.ndarray)
    assert pixels.shape == (20, 40, 3)
    assert pixels.flags.writeable


@pytest.mark.anyio
@pytest.mark.usefixtures("no_opencv")
async def test_missing_opencv_is_reported_once_and_only_for_images() -> None:
    class Brightness(Model[Image]):
        task = "predict"

        @batched(max_wait_ms=0)
        def forward(self, images: list[Image]) -> list[float]:
            return [float(image.mean()) for image in images]

    class Echo(Model[str]):
        task = "predict"

        @batched(max_wait_ms=0)
        def forward(self, texts: list[str]) -> list[str]:
            return texts

    data = image_file(PilImage.new("RGB", (4, 2)), "JPEG")
    with capture_logs() as logs:
        async with Engine(Brightness()) as engine:
            _ = await engine.infer_many([data, data, data])
        async with Engine(Echo()) as engine:
            _ = await engine.infer("a")
    (warning,) = [entry for entry in logs if entry["event"] == "opencv_not_available"]
    assert warning["log_level"] == "warning"
    assert "libGL" in warning["reason"]
    assert "slower" in warning["hint"]


def reducing(scale: float) -> ImageDecoder:
    return ImageDecoder(least_scale=lambda height, width: scale)


@pytest.mark.parametrize(
    ("scale", "shape"),
    [
        (2.0, (301, 403)),
        (0.6, (301, 403)),
        (0.5, (151, 202)),
        (0.3, (151, 202)),
        (0.25, (76, 101)),
        (0.01, (38, 51)),
    ],
)
def test_jpeg_is_decoded_no_smaller_than_the_model_needs(scale: float, shape: tuple[int, int]) -> None:
    pixels = reducing(scale).decode(image_file(PilImage.new("RGB", (403, 301), (255, 0, 0)), "JPEG"))
    assert isinstance(pixels, np.ndarray)
    assert pixels.shape == (*shape, 3)
    assert pixels[0, 0, 0] > 250 and pixels[0, 0, 2] < 5
    assert full_size(pixels) == (301, 403)


@pytest.mark.parametrize("orientation", range(1, 9))
def test_reduced_image_knows_its_size_after_the_exif_rotation(orientation: int) -> None:
    exif = PilImage.Exif()
    exif[0x0112] = orientation
    pixels = reducing(0.25).decode(image_file(PilImage.new("RGB", (403, 301)), "JPEG", exif=exif))
    assert isinstance(pixels, np.ndarray)
    is_turned = orientation >= 5
    assert pixels.shape == ((101, 76, 3) if is_turned else (76, 101, 3))
    assert full_size(pixels) == ((403, 301) if is_turned else (301, 403))


def test_photo_with_more_pictures_behind_it_is_reduced() -> None:
    photo = PilImage.new("RGB", (400, 300), (255, 0, 0))
    data = image_file(photo, "MPO", save_all=True, append_images=[photo.resize((40, 30))])
    pixels = reducing(0.25).decode(data)
    assert isinstance(pixels, np.ndarray)
    assert pixels.shape == (75, 100, 3)
    assert full_size(pixels) == (300, 400)


def test_other_formats_are_decoded_in_full() -> None:
    pixels = reducing(0.1).decode(image_file(PilImage.new("RGB", (400, 300))))
    assert isinstance(pixels, np.ndarray)
    assert pixels.shape == (300, 400, 3)
    assert full_size(pixels) == (300, 400)


def test_limit_of_pixels_is_for_the_full_size() -> None:
    data = image_file(PilImage.new("RGB", (100, 100)), "JPEG")
    with pytest.raises(InvalidInputError, match="10000 pixels"):
        _ = ImageDecoder(max_pixels=9999, least_scale=lambda height, width: 0.1).decode(data)


@pytest.mark.usefixtures("no_opencv")
def test_jpeg_is_reduced_without_opencv() -> None:
    pixels = reducing(0.25).decode(image_file(PilImage.new("RGB", (403, 301), (255, 0, 0)), "JPEG"))
    assert isinstance(pixels, np.ndarray)
    assert pixels.shape == (76, 101, 3)
    assert pixels.flags.writeable
    assert full_size(pixels) == (301, 403)


@pytest.mark.anyio
async def test_model_says_how_small_its_images_may_be() -> None:
    class Sizes(Model[Image]):
        task = "predict"

        def least_image_scale(self, height: int, width: int) -> float:
            return 100 / max(height, width)

        @batched(max_wait_ms=0)
        def forward(self, images: list[Image]) -> list[tuple[tuple[int, ...], tuple[int, int]]]:
            return [(image.shape, full_size(image)) for image in images]

    async with Engine(Sizes()) as engine:
        result = await engine.infer_many(
            [image_file(PilImage.new("RGB", (400, 200)), "JPEG"), np.zeros((200, 400, 3), np.uint8)]
        )
    assert result == [((50, 100, 3), (200, 400)), ((200, 400, 3), (200, 400))]
