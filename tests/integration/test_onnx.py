"""ONNX files, compared with the libraries they were exported from."""

# ultralytics, onnx, and scikit-learn are too loosely typed to check here.
# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportIndexIssue=false
# pyright: reportOptionalMemberAccess=false, reportCallIssue=false, reportGeneralTypeIssues=false
# pyright: reportReturnType=false

import asyncio
import shutil
from pathlib import Path

import httpx
import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image as PilImage
from skl2onnx import to_onnx
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from structlog.testing import capture_logs
from ultralytics import YOLO
from ultralytics.utils import ASSETS

from anybatch import Engine, InvalidInputError, Model
from anybatch.presets import PresetError
from anybatch.presets import onnx as onnx_preset
from anybatch.presets import yolo as yolo_preset
from anybatch.server.app import ServerSettings, create_app
from anybatch.server.metrics import ServerMetrics

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

IMAGES = [ASSETS / "bus.jpg", ASSETS / "zidane.jpg"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def run_all(
    model: Model[object], inputs: list[object], params: dict[str, object] | None = None
) -> tuple[list[dict], int]:
    """Send every input as a request of its own; return the outputs and the largest batch."""
    async with Engine(model, max_pending=1000) as engine:
        records = [engine.new_request() for _ in inputs]
        results = await asyncio.gather(
            *(engine.infer_many([item], params, request=record) for item, record in zip(inputs, records, strict=True))
        )
    return [result[0] for result in results], max(record.stages["forward"].largest_batch for record in records)


def export_yolo(name: str, folder: Path, **options: object) -> str:
    cache = folder.parent / "yolo-onnx-weights"
    cache.mkdir(exist_ok=True)
    weights = cache / f"{name}.pt"
    if not weights.exists():
        _ = YOLO(str(weights))
    _ = shutil.copy(weights, folder)
    # The ONNX exporter of PyTorch uses APIs that PyTorch itself deprecated.
    return str(YOLO(str(folder / f"{name}.pt")).export(format="onnx", simplify=False, **options))


def save(folder: Path, nodes: list, inputs: list, outputs: list, constants: list | None = None) -> str:
    graph = helper.make_graph(nodes, "test", inputs, outputs, constants or [])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    path = str(folder / "model.onnx")
    onnx.save(model, path)
    return path


def tensor(name: str, shape: list, kind: int = TensorProto.FLOAT) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, kind, shape)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("name", "options"),
    [
        ("yolo11n", {"dynamic": True}),
        ("yolo11n", {"dynamic": False}),
        ("yolo11n", {"dynamic": False, "imgsz": [384, 640]}),
        ("yolo11n", {"dynamic": True, "nms": True}),
        ("yolo11n", {"dynamic": True, "nms": True, "batch": 4}),
        ("yolo26n", {"dynamic": True}),
        ("yolo11n-seg", {"dynamic": True}),
    ],
)
async def test_yolo_matches_ultralytics(name: str, options: dict[str, object], tmp_path: Path) -> None:
    path = export_yolo(name, tmp_path, **options)
    images = IMAGES * 3
    params = {"mask_format": "rle"} if name.endswith("-seg") else {}
    outputs, largest = await run_all(onnx_preset.create(path, device="cpu"), [i.read_bytes() for i in images], params)
    # Exported NMS works on at most as many images as it was exported for.
    can_batch = options["dynamic"] and not (options.get("nms") and "batch" not in options)
    assert (largest > 1) == can_batch
    reference = YOLO(path, task="segment" if name.endswith("-seg") else "detect")
    size = options.get("imgsz", 640)
    for image, output in zip(images, outputs, strict=True):
        expected = reference.predict(
            PilImage.open(image), device="cpu", imgsz=size, iou=0.7, retina_masks=True, verbose=False
        )[0]
        found = output["detections"]
        assert [item["label_id"] for item in found] == expected.boxes.cls.int().tolist() != []
        np.testing.assert_allclose([item["score"] for item in found], expected.boxes.conf, atol=1e-4)
        np.testing.assert_allclose([item["box"] for item in found], expected.boxes.xyxy, atol=0.05)
        if expected.masks is not None:
            for item, mask in zip(found, expected.masks.data.numpy(), strict=True):
                counts = item["mask"]["counts"]
                pixels = np.repeat(np.arange(len(counts)) % 2, counts).reshape(item["mask"]["size"], order="F")
                assert (pixels != mask).sum() <= 0.001 * mask.sum()


@pytest.mark.filterwarnings("ignore")
async def test_yolo_classifier_matches_ultralytics(tmp_path: Path) -> None:
    path = export_yolo("yolo11n-cls", tmp_path, dynamic=True)
    outputs, largest = await run_all(onnx_preset.create(path, device="cpu"), [i.read_bytes() for i in IMAGES * 3])
    assert largest > 1
    reference = YOLO(path, task="classify")
    for image, output in zip(IMAGES * 3, outputs, strict=True):
        # Older versions do not take the size from the file.
        expected = reference.predict(PilImage.open(image), imgsz=224, device="cpu", verbose=False)[0]
        assert [entry["label_id"] for entry in output["top"]] == expected.probs.top5
        assert output["label"] == expected.names[expected.probs.top1]
        np.testing.assert_allclose([entry["score"] for entry in output["top"]], expected.probs.top5conf, atol=1e-4)


@pytest.mark.filterwarnings("ignore")
def test_yolo_of_a_fixed_size_rejects_another_one(tmp_path: Path) -> None:
    path = export_yolo("yolo11n", tmp_path, dynamic=False)
    with pytest.raises(PresetError, match="exported for 640x640 images only"):
        _ = onnx_preset.create(path, device="cpu", imgsz=320)
    with pytest.raises(PresetError, match="without naming the preset"):
        _ = yolo_preset.create(path)


async def test_sklearn_classifier_matches_predict_proba(tmp_path: Path) -> None:
    rows, target = load_iris(return_X_y=True)
    classifier = LogisticRegression(max_iter=1000).fit(rows, target)
    path = tmp_path / "iris.onnx"
    _ = path.write_bytes(to_onnx(classifier, rows[:1].astype(np.float32)).SerializeToString())
    outputs, largest = await run_all(onnx_preset.create(str(path)), rows.tolist())
    assert largest > 1
    assert [output["output"]["output_label"] for output in outputs] == classifier.predict(rows).tolist()
    scores = [list(output["output"]["output_probability"].values()) for output in outputs]
    np.testing.assert_allclose(scores, classifier.predict_proba(rows), atol=1e-5)


def sum_of_tokens(folder: Path) -> str:
    """A model with two inputs of variable length: the sum of ids where the mask is set."""
    return save(
        folder,
        [helper.make_node("Mul", ["ids", "mask"], ["kept"]), helper.make_node("ReduceSum", ["kept", "axis"], ["sum"], keepdims=0)],
        [tensor(name, ["batch", "length"], TensorProto.INT64) for name in ("ids", "mask")],
        [tensor("sum", ["batch"], TensorProto.INT64)],
        [helper.make_tensor("axis", TensorProto.INT64, [1], [1])],
    )  # fmt: skip


async def test_named_inputs_of_different_lengths(tmp_path: Path) -> None:
    items = [{"ids": list(range(n)), "mask": [1] * (n - 1) + [0]} for n in (3, 5, 3, 5, 9)]
    outputs, largest = await run_all(onnx_preset.create(sum_of_tokens(tmp_path)), items)
    assert [int(output["output"]) for output in outputs] == [sum(range(n - 1)) for n in (3, 5, 3, 5, 9)]
    assert largest == 2


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ({"ids": [1]}, "mask: Field required"),
        ({"ids": [1], "mask": [1], "extra": [1]}, "extra: Extra inputs"),
        ({"ids": [[1]], "mask": [1]}, "ids.0: .*integer"),
        ({"ids": [2**70], "mask": [1]}, "ids: .*must fit int64"),
    ],
)
async def test_wrong_input_is_the_mistake_of_the_client(tmp_path: Path, item: object, message: str) -> None:
    async with Engine(onnx_preset.create(sum_of_tokens(tmp_path))) as engine:
        with pytest.raises(InvalidInputError, match=message):
            _ = await engine.infer(item)


async def test_wrong_and_uneven_shapes_are_rejected(tmp_path: Path) -> None:
    path = save(
        tmp_path, [helper.make_node("Relu", ["x"], ["y"])], [tensor("x", ["n", 2, 2])], [tensor("y", ["n", 2, 2])]
    )
    async with Engine(onnx_preset.create(path)) as engine:
        result = await engine.infer([[1, -2], [3, 4]])
        np.testing.assert_array_equal(result.output["output"], [[1, 0], [3, 4]])
        with pytest.raises(InvalidInputError, match=r"expected the shape \[2, 2\], got \[1, 2\]"):
            _ = await engine.infer([[1, 2]])
        with pytest.raises(InvalidInputError, match="equal lengths"):
            _ = await engine.infer([[1, 2], [3]])


async def test_fixed_batch_of_one_is_served_with_a_warning(tmp_path: Path) -> None:
    path = save(tmp_path, [helper.make_node("Relu", ["x"], ["y"])], [tensor("x", [1, 2])], [tensor("y", [1, 2])])
    with capture_logs() as logs:
        outputs, largest = await run_all(onnx_preset.create(path), [[n, -n] for n in range(5)])
    assert [output["output"].tolist() for output in outputs] == [[n, 0] for n in range(5)]
    assert largest == 1
    assert [line["event"] for line in logs if line["log_level"] == "warning"] == ["onnx_batching_disabled"]


def test_models_that_cannot_share_a_batch_are_refused(tmp_path: Path) -> None:
    relu = [helper.make_node("Relu", ["x"], ["y"])]
    with pytest.raises(PresetError, match="batches of exactly 4"):
        _ = onnx_preset.create(save(tmp_path, relu, [tensor("x", [4, 2])], [tensor("y", [4, 2])]))
    with pytest.raises(PresetError, match="without a batch axis"):
        _ = onnx_preset.create(save(tmp_path, relu, [tensor("x", [])], [tensor("y", [])]))
    # All rows with a non-zero value, in one list for the whole batch.
    found = [helper.make_node("NonZero", ["x"], ["raw"]), helper.make_node("Transpose", ["raw"], ["y"])]
    path = save(tmp_path, found, [tensor("x", ["n", 2])], [tensor("y", ["found", 2], TensorProto.INT64)])
    with pytest.raises(PresetError, match="cannot be split between requests"):
        onnx_preset.create(path).load()


def test_unusable_files_and_devices_are_explained(tmp_path: Path) -> None:
    with pytest.raises(PresetError, match="There is no file"):
        _ = onnx_preset.create("missing.onnx")
    broken = tmp_path / "broken.onnx"
    _ = broken.write_bytes(b"not a model")
    with pytest.raises(PresetError, match="cannot load"):
        _ = onnx_preset.create(str(broken))
    with pytest.raises(PresetError, match="Unknown device"):
        _ = onnx_preset.create(str(broken), device="gpu")


async def test_served_over_http(tmp_path: Path) -> None:
    engine = Engine(onnx_preset.create(sum_of_tokens(tmp_path)))
    app = create_app(engine, ServerSettings(model_name="sum"), ServerMetrics())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client,
    ):
        items = [{"ids": [1, 2], "mask": [1, 1]}, {"ids": [5, 7, 9], "mask": [0, 1, 1]}]
        response = await client.post("/v1/predict", json={"input": items})
        assert [entry["output"] for entry in response.json()["data"]] == [3, 16]
        assert (await client.get("/openapi.json")).status_code == 200
