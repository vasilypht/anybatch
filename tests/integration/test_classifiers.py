"""Classification and regression presets, compared with their libraries.

``timm`` is tested on random weights: they exercise the same path as trained
ones, and nothing has to be downloaded.
"""

# ultralytics and scikit-learn are too loosely typed to check here.
# pyright: reportAttributeAccessIssue=false, reportArgumentType=false, reportIndexIssue=false
# pyright: reportOptionalMemberAccess=false, reportReturnType=false, reportCallIssue=false

import asyncio
import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import timm
import torch
from PIL import Image as PilImage
from sklearn.compose import make_column_transformer
from sklearn.datasets import load_diabetes, load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC
from ultralytics import YOLO
from ultralytics.utils import ASSETS

from anybatch import Engine, InvalidInputError, Model, Params
from anybatch.presets import PresetError
from anybatch.presets import sklearn as sklearn_preset
from anybatch.presets import timm as timm_preset
from anybatch.presets import yolo as yolo_preset

pytestmark = [pytest.mark.integration, pytest.mark.anyio]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def run_together[InputT, ParamsT: Params](model: Model[InputT, ParamsT], inputs: list[object]) -> list[dict]:
    """Send every input as a request of its own, and check that they shared batches."""
    async with Engine(model, max_pending=1000) as engine:
        records = [engine.new_request() for _ in inputs]
        results = await asyncio.gather(
            *(engine.infer_many([item], request=record) for item, record in zip(inputs, records, strict=True))
        )
    assert max(record.stages["forward"].largest_batch for record in records) > 1
    return [result[0] for result in results]


def save(estimator: object, folder: Path) -> str:
    path = folder / "model.joblib"
    _ = joblib.dump(estimator, path)
    return str(path)


def photo(seed: int, size: tuple[int, int]) -> bytes:
    pixels = np.random.default_rng(seed).integers(0, 255, (*size, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    PilImage.fromarray(pixels).resize((size[1] * 3, size[0] * 3)).save(buffer, "PNG")
    return buffer.getvalue()


async def test_yolo_classifier_matches_ultralytics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    images = [ASSETS / "bus.jpg", ASSETS / "zidane.jpg"]
    model = yolo_preset.create("yolo11n-cls.pt", device="cpu")
    outputs = await run_together(model, [image.read_bytes() for image in images * 4])
    reference = YOLO("yolo11n-cls.pt")
    for image, output in zip(images * 4, outputs, strict=True):
        expected = reference.predict(PilImage.open(image), device="cpu", verbose=False)[0]
        assert [entry["label_id"] for entry in output["top"]] == expected.probs.top5
        assert output["label"] == expected.names[expected.probs.top1]
        np.testing.assert_allclose([entry["score"] for entry in output["top"]], expected.probs.top5conf, atol=1e-4)


async def test_timm_checkpoint_matches_timm(tmp_path: Path) -> None:
    _ = torch.manual_seed(0)
    network = timm.create_model("resnet18", num_classes=3).eval()
    torch.save(network.state_dict(), tmp_path / "best.pth")
    _ = (tmp_path / "names.txt").write_text("cat\ndog\nfish\n")
    model = timm_preset.create(
        "resnet18", checkpoint=str(tmp_path / "best.pth"), labels=[str(tmp_path / "names.txt")], device="cpu"
    )
    images = [photo(seed, (60 + 20 * seed, 100)) for seed in range(6)]
    outputs = await run_together(model, images)
    config = timm.data.resolve_model_data_config(network)
    transform = timm.data.create_transform(**config, is_training=False)
    for image, output in zip(images, outputs, strict=True):
        with torch.inference_mode():
            pixels = transform(PilImage.open(io.BytesIO(image)).convert("RGB"))
            expected = network(pixels[None]).softmax(1)[0]
        scores = {entry["label"]: entry["score"] for entry in output["top"]}
        assert output["label"] == ["cat", "dog", "fish"][int(expected.argmax())]
        np.testing.assert_allclose([scores[name] for name in ("cat", "dog", "fish")], expected, atol=1e-4)


def test_timm_explains_wrong_names_and_missing_labels(tmp_path: Path) -> None:
    with pytest.raises(PresetError, match="Similar names: .*resnet18"):
        _ = timm_preset.create("resnet18.wrong_tag")
    with pytest.raises(PresetError, match="no weights 'resnet1'"):
        _ = timm_preset.create("resnet1")
    assert timm_preset.create("resnet18.a1_in1k", device="cpu").task == "classify"
    with pytest.raises(PresetError, match="add --labels"):
        _ = timm_preset.create("resnet18", checkpoint=str(tmp_path / "best.pth"))


async def test_classifier_matches_predict_proba(tmp_path: Path) -> None:
    rows, target = load_iris(return_X_y=True)
    forest = RandomForestClassifier(20, random_state=0).fit(rows, target)
    model = sklearn_preset.create(save(forest, tmp_path), labels=["setosa", "versicolor", "virginica"])
    outputs = await run_together(model, rows.tolist())
    expected = forest.predict_proba(rows)
    assert [output["label_id"] for output in outputs] == expected.argmax(1).tolist()
    np.testing.assert_allclose([output["score"] for output in outputs], expected.max(1), atol=1e-4)
    assert outputs[0]["label"] == "setosa"


async def test_classifier_without_probabilities_has_no_score(tmp_path: Path) -> None:
    rows, target = load_iris(return_X_y=True)
    names = np.array(["setosa", "versicolor", "virginica"])[target]
    classifier = LinearSVC(random_state=0).fit(rows, names)
    outputs = await run_together(sklearn_preset.create(save(classifier, tmp_path)), rows.tolist())
    assert [output["label"] for output in outputs] == classifier.predict(rows).tolist()
    assert outputs[0]["score"] is None


async def test_regressor_matches_predict(tmp_path: Path) -> None:
    rows, target = load_diabetes(return_X_y=True)
    regressor = LinearRegression().fit(rows, target)
    model = sklearn_preset.create(save(regressor, tmp_path))
    assert model.task == "predict"
    outputs = await run_together(model, rows.tolist())
    np.testing.assert_allclose(outputs, regressor.predict(rows))


@pytest.fixture
def pipeline_file(tmp_path: Path) -> str:
    table = pd.DataFrame(
        {"age": [20, 35, None, 60, 41, 18], "city": ["Moscow", "Kazan", "Kazan", "Omsk", "Omsk", "Moscow"]}
    )
    columns = make_column_transformer((SimpleImputer(), ["age"]), (OneHotEncoder(handle_unknown="ignore"), ["city"]))
    return save(make_pipeline(columns, LogisticRegression()).fit(table, ["a", "b", "b", "b", "a", "a"]), tmp_path)


async def test_pipeline_takes_columns_by_name_in_any_order(pipeline_file: str) -> None:
    rows = [{"age": 30, "city": "Kazan"}, {"city": "Omsk", "age": None}, [30, "Kazan"], {"age": 19.5, "city": "Perm"}]
    outputs = await run_together(sklearn_preset.create(pipeline_file), rows)
    table = pd.DataFrame({"age": [30, None, 30, 19.5], "city": ["Kazan", "Omsk", "Kazan", "Perm"]})
    expected = joblib.load(pipeline_file).predict_proba(table)
    np.testing.assert_allclose([output["score"] for output in outputs], expected.max(1), atol=1e-4)


async def test_row_with_only_missing_values_does_not_depend_on_its_batch(pipeline_file: str) -> None:
    async with Engine(sklearn_preset.create(pipeline_file)) as engine:
        alone = await engine.infer({"age": None, "city": "Omsk"})
        together = await engine.infer_many([{"age": None, "city": "Omsk"}, {"age": 50, "city": "Kazan"}])
    assert alone.output == together[0]


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"age": 30}, r"missing columns: \['city'\]"),
        ({"age": 30, "city": "Omsk", "sex": "f"}, r"unknown columns: \['sex'\]"),
        ([30], "expects 2 values, got 1"),
        ({"age": "old", "city": "Omsk"}, "check the types"),
        ({"age": 10**400, "city": "Omsk"}, "check the types"),
        ({"age": [1], "city": "Omsk"}, "valid"),
    ],
)
async def test_wrong_row_is_the_mistake_of_the_client(pipeline_file: str, row: object, message: str) -> None:
    async with Engine(sklearn_preset.create(pipeline_file)) as engine:
        good, bad = await asyncio.gather(
            engine.infer({"age": 30, "city": "Kazan"}), engine.infer(row), return_exceptions=True
        )
    assert not isinstance(good, BaseException)
    assert isinstance(bad, InvalidInputError)
    assert "old" not in str(bad)
    with pytest.raises(InvalidInputError, match=message):
        raise bad


async def test_number_in_a_column_of_words_is_the_mistake_of_the_client(pipeline_file: str) -> None:
    async with Engine(sklearn_preset.create(pipeline_file)) as engine:
        # Alone: next to words, pandas keeps the number as an object, which the encoder ignores.
        with pytest.raises(InvalidInputError, match="check the types"):
            _ = await engine.infer({"age": 30, "city": 5})


def test_file_with_something_else_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(PresetError, match="holds a dict, which has no predict method"):
        _ = sklearn_preset.create(save({"a": 1}, tmp_path))
    with pytest.raises(PresetError, match="There is no file"):
        _ = sklearn_preset.create(str(tmp_path / "missing.joblib"))
