"""OpenCV and Pillow read the same pixels, so installing OpenCV changes only the speed."""

import io

import cv2
import numpy as np
import pytest
from PIL import Image as PilImage
from PIL import ImageOps
from ultralytics.utils import ASSETS, checks

from anybatch import InvalidInputError
from anybatch.inputs import ImageDecoder

pytestmark = pytest.mark.integration


def jpeg(mode: str = "RGB", *, orientation: int = 1, **options: object) -> bytes:
    # An odd size: rounding of the chroma planes shows up at the edges.
    photo = PilImage.open(ASSETS / "bus.jpg").convert(mode).crop((0, 0, 405, 539))
    exif = PilImage.Exif()
    exif[0x0112] = orientation
    buffer = io.BytesIO()
    photo.save(buffer, "JPEG", exif=exif, **options)
    return buffer.getvalue()


CASES = {
    "4:4:4": jpeg(subsampling=0),
    "4:2:2": jpeg(subsampling=1),
    "4:2:0": jpeg(subsampling=2),
    "progressive": jpeg(progressive=True),
    "gray": jpeg("L"),
    "cmyk": jpeg("CMYK"),
    "trailing bytes": jpeg() + b"maker notes",
    **{f"orientation {value}": jpeg(orientation=value) for value in range(2, 9)},
}


@pytest.mark.parametrize("data", CASES.values(), ids=CASES.keys())
def test_pixels_are_those_of_pillow(data: bytes) -> None:
    pixels = ImageDecoder().decode(data)
    expected = np.array(ImageOps.exif_transpose(PilImage.open(io.BytesIO(data))).convert("RGB"))
    np.testing.assert_array_equal(pixels, expected)
    assert isinstance(pixels, np.ndarray)
    assert pixels.flags.writeable


def test_opencv_does_the_work(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real_decode = cv2.imdecode

    def imdecode(data: np.ndarray, flags: int) -> np.ndarray:
        calls.append(len(data))
        return real_decode(data, flags)  # pyright: ignore[reportReturnType]

    monkeypatch.setattr(cv2, "imdecode", imdecode)
    _ = ImageDecoder().decode(jpeg())
    assert len(calls) == 1


def test_cut_off_file_is_rejected() -> None:
    data = jpeg()
    with pytest.raises(InvalidInputError, match="not a readable image"):
        _ = ImageDecoder().decode(data[: len(data) // 2])


@pytest.mark.parametrize("data", [b"not an image", jpeg()[:100], b"\x89PNG\r\n\x1a\n"], ids=["text", "jpeg", "png"])
def test_unreadable_file_does_not_make_ultralytics_install_packages(
    data: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested: list[object] = []
    monkeypatch.setattr(checks, "check_requirements", requested.append)
    with pytest.raises(InvalidInputError):
        _ = ImageDecoder().decode(data)
    assert requested == []
