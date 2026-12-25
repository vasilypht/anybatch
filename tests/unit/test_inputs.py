"""What clients may send and how it reaches the model."""

import base64
import io

import numpy as np
import pytest
from PIL import Image as PilImage

from anybatch import Image, InvalidInputError
from anybatch.inputs import ImageDecoder, build_parser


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
    assert build_parser(input_type).split(value) == expected


def test_wrong_type_is_explained_without_quoting_the_value() -> None:
    with pytest.raises(InvalidInputError, match="valid number") as caught:
        _ = build_parser(list[float]).parse([1, "secret"])
    assert "secret" not in str(caught.value)
