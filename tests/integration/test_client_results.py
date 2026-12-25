"""The typed results of the Python client, against what the presets really return.

A preset that renames a field passes its own tests but breaks these::

    uv run --all-extras pytest -m integration tests/integration/test_client_results.py
"""

import io
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast, override

import httpx2
import joblib
import numpy as np
import pytest
from anybatch_client import AsyncClient, PolygonMask, RleMask
from PIL import Image as PilImage
from PIL import ImageDraw, ImageFont
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.svm import LinearSVC
from ultralytics.utils import ASSETS

from anybatch import Engine, Model, Params
from anybatch.presets import easyocr as easyocr_preset
from anybatch.presets import sklearn as sklearn_preset
from anybatch.presets import yolo as yolo_preset
from anybatch.server.app import ServerSettings, create_app
from anybatch.server.metrics import ServerMetrics

pytestmark = [pytest.mark.integration, pytest.mark.anyio]
BUS = ASSETS / "bus.jpg"


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def workdir(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """The folder of the preset tests, so that weights are downloaded once."""
    path = tmp_path_factory.getbasetemp().parent / "anybatch-weights"
    path.mkdir(exist_ok=True)
    monkeypatch.chdir(path)


class AppClient(AsyncClient):
    """Talks to a server application in the same process."""

    def __init__(self, app: httpx2.ASGITransport) -> None:
        # _build_http runs inside the base constructor.
        self.app: httpx2.ASGITransport = app
        super().__init__("http://test")

    @override
    def _build_http(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=self.app, timeout=self._timeout)


@asynccontextmanager
async def serving(preset: object) -> AsyncGenerator[AsyncClient, None]:
    # Presets return unions of models, which the type parameters cannot express.
    model = cast(Model[object, Params], preset)
    app = create_app(Engine(model), ServerSettings(model_name="preset"), ServerMetrics())
    async with app.router.lifespan_context(app), AppClient(httpx2.ASGITransport(app)) as client:
        yield client


@pytest.mark.usefixtures("workdir")
async def test_yolo_detection() -> None:
    async with serving(yolo_preset.create("yolo11n.pt", device="cpu")) as client:
        result = await client.detect(BUS, conf=0.5, classes=[5])
    with PilImage.open(BUS) as image:
        assert (result.width, result.height) == image.size
    assert [found.label for found in result.detections] == ["bus"]


@pytest.mark.usefixtures("workdir")
async def test_yolo_segmentation() -> None:
    async with serving(yolo_preset.create("yolo11n-seg.pt", device="cpu")) as client:
        outlines = await client.segment(BUS)
        exact = await client.segment(BUS, mask_format="rle")
    assert outlines.detections and exact.detections
    assert all(isinstance(found.mask, PolygonMask) for found in outlines.detections)
    assert all(isinstance(found.mask, RleMask) for found in exact.detections)


@pytest.mark.usefixtures("workdir")
async def test_yolo_classification() -> None:
    async with serving(yolo_preset.create("yolo11n-cls.pt", device="cpu")) as client:
        result = await client.classify(BUS, top_k=3)
    assert len(result.top) == 3
    assert result.label == result.top[0].label


# EasyOCR asks for pinned memory even without a GPU.
@pytest.mark.filterwarnings("ignore:'pin_memory'")
async def test_easyocr() -> None:
    image = PilImage.new("RGB", (640, 120), "white")
    ImageDraw.Draw(image).text((30, 30), "Hello world", fill="black", font=ImageFont.load_default(size=40))
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    async with serving(easyocr_preset.create(("en",), device="cpu")) as client:
        result = await client.ocr(buffer.getvalue(), min_score=0.1)
    assert result.text.replace("\n", " ") == "Hello world"
    assert all(len(line.polygon) == 4 for line in result.lines)


async def test_sklearn(tmp_path: Path) -> None:
    rows, path = np.array([[0.0], [1.0], [2.0], [3.0]]), tmp_path / "model.joblib"
    for estimator, has_score in ((LogisticRegression(), True), (LinearSVC(), False)):
        _ = joblib.dump(estimator.fit(rows, ["no", "no", "yes", "yes"]), path)
        async with serving(sklearn_preset.create(str(path))) as client:
            results = await client.classify_many(rows.tolist(), top_k=1)
        assert [result.label for result in results] == ["no", "no", "yes", "yes"]
        assert (results[0].score is not None) == has_score
    _ = joblib.dump(LinearRegression().fit(rows, rows[:, 0] * 2), path)
    async with serving(sklearn_preset.create(str(path))) as client:
        assert (await client.predict([5.0])).output == pytest.approx(10)
