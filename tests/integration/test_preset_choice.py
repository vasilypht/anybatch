"""Presets chosen by files that the real libraries wrote."""

# joblib and timm declare narrower types than they document, and results of a model are plain objects.
# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportIndexIssue=false

import io
from pathlib import Path

import joblib
import numpy as np
import pytest
import timm
import torch
from PIL import Image as PilImage
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from timm.models import save_for_hf
from transformers import BertConfig, BertForSequenceClassification, BertModel, BertTokenizer
from ultralytics import YOLO

from anybatch import Engine
from anybatch.config import Given
from anybatch.detection import UnknownModelError, detect_model
from anybatch.loading import create_model, resolve_model

pytestmark = [pytest.mark.integration, pytest.mark.anyio]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def save_bert(folder: Path, network: type[BertForSequenceClassification | BertModel]) -> Path:
    folder.mkdir()
    vocabulary = folder / "vocab.txt"
    _ = vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "invoice"]), encoding="utf-8")
    config = BertConfig(vocab_size=6, hidden_size=8, num_hidden_layers=1, num_attention_heads=1, intermediate_size=8)
    network(config).save_pretrained(folder)
    _ = BertTokenizer(vocab_file=str(vocabulary)).save_pretrained(folder)
    return folder


def test_folders_of_hugging_face(tmp_path: Path) -> None:
    assert detect_model(save_bert(tmp_path / "classifier", BertForSequenceClassification)).preset == "transformers"
    encoder = Transformer(str(save_bert(tmp_path / "bert", BertModel)))
    SentenceTransformer(modules=[encoder, Pooling(8)], device="cpu").save(str(tmp_path / "embedder"))
    assert detect_model(tmp_path / "embedder").preset == "embeddings"
    with pytest.raises(UnknownModelError, match="BertModel"):
        _ = detect_model(tmp_path / "bert")


def test_yolo_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _ = YOLO("yolo11n.pt")
    found = detect_model(Path("yolo11n.pt"))
    assert (found.preset, found.reason) == ("yolo", "the file holds ultralytics.nn.tasks.DetectionModel")


@pytest.mark.parametrize("compress", [0, 3, ("xz", 3), ("bz2", 3), ("gzip", 3)])
def test_pipeline_saved_with_joblib(tmp_path: Path, compress: int | tuple[str, int]) -> None:
    rows = np.random.default_rng(0).random((20, 3))
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(rows, rows[:, 0] > 0.5)
    _ = joblib.dump(model, tmp_path / "churn.model", compress=compress)
    found = detect_model(tmp_path / "churn.model")
    assert (found.preset, found.reason) == ("sklearn", "the file holds sklearn.pipeline.Pipeline")


@pytest.mark.parametrize("is_new_format", [True, False])
def test_files_of_torch_that_are_not_yolo(tmp_path: Path, is_new_format: bool) -> None:
    network = timm.create_model("resnet18", num_classes=2)
    for content, message in ((network.state_dict(), "only weights"), (network, r"holds timm\.models\.resnet\.ResNet")):
        torch.save(content, tmp_path / "best.pt", _use_new_zipfile_serialization=is_new_format)
        with pytest.raises(UnknownModelError, match=message):
            _ = detect_model(tmp_path / "best.pt")


async def test_folder_of_timm_is_served(tmp_path: Path) -> None:
    _ = torch.manual_seed(0)
    network = timm.create_model("resnet18", num_classes=3).eval()
    save_for_hf(network, tmp_path / "animals", model_config={"label_names": ["cat", "dog", "fish"]})
    target = resolve_model(str(tmp_path / "animals"))
    assert (target.preset, target.name) == ("timm", "animals")
    options = {**target.options, "device": "cpu"}
    model = create_model(target.factory, {name: Given(value, f"--{name}") for name, value in options.items()})
    pixels = np.random.default_rng(0).integers(0, 255, (90, 120, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    PilImage.fromarray(pixels).save(buffer, "PNG")
    async with Engine(model) as engine:
        [output] = await engine.infer_many([buffer.getvalue()])
    transform = timm.data.create_transform(**timm.data.resolve_model_data_config(network), is_training=False)
    with torch.inference_mode():
        expected = network(transform(PilImage.fromarray(pixels))[None]).softmax(1)[0]
    scores = {entry["label"]: entry["score"] for entry in output["top"]}
    np.testing.assert_allclose([scores[name] for name in ("cat", "dog", "fish")], expected, atol=1e-4)
