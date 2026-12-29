"""Choosing a preset by the contents of a file, without the libraries that wrote it."""

import bz2
import gzip
import json
import lzma
import pickle
import sys
import zipfile
import zlib
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import override

import pytest

from anybatch.detection import Detected, UnknownModelError, detect_model

OLD_TORCH_NUMBER = 0x1950A86A20F9469CFC6C
CLASSIFIER = {"architectures": ["BertForSequenceClassification"]}


class Trap:
    """Creates a file when it is unpickled."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @override
    def __reduce__(self) -> tuple[object, ...]:
        return Path.touch, (self.path,)


@pytest.fixture
def make(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], object]:
    """Make an object of a class with the given full name."""

    def make_object(full_name: str) -> object:
        module_name, _, name = full_name.rpartition(".")
        module = ModuleType(module_name)
        cls = type(name, (), {"__module__": module_name})
        setattr(module, name, cls)
        # Pickle imports the class to check that it is the same one.
        for index, character in enumerate(module_name):
            if character == ".":
                monkeypatch.setitem(sys.modules, module_name[:index], ModuleType(module_name[:index]))
        monkeypatch.setitem(sys.modules, module_name, module)
        return cls()

    return make_object


def save_torch(path: Path, content: object, *extra: str) -> Path:
    """Write a file as torch.save does."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("best/data.pkl", pickle.dumps(content, protocol=2))
        for name in extra:
            archive.writestr(name, b"")
    return path


def save_old_torch(path: Path, content: object) -> Path:
    """Write a file as torch.save did before PyTorch 1.6."""
    parts = (OLD_TORCH_NUMBER, 1001, {"little_endian": True}, content, ["0"])
    _ = path.write_bytes(b"".join(pickle.dumps(part, protocol=2) for part in parts) + b"raw numbers")
    return path


def save_folder(path: Path, **files: object) -> Path:
    path.mkdir()
    for name, content in files.items():
        _ = (path / f"{name}.json").write_text(json.dumps(content))
    return path


@pytest.mark.parametrize("save", [save_torch, save_old_torch])
def test_yolo_is_recognized_by_its_class(
    tmp_path: Path, make: Callable[[str], object], save: Callable[[Path, object], Path]
) -> None:
    path = save(tmp_path / "best.pt", {"epoch": 3, "model": make("ultralytics.nn.tasks.SegmentationModel")})
    assert detect_model(path) == Detected("yolo", str(path), "the file holds ultralytics.nn.tasks.SegmentationModel")


def test_yolo_must_have_the_suffix_that_ultralytics_reads(tmp_path: Path, make: Callable[[str], object]) -> None:
    path = save_torch(tmp_path / "best.pth", make("ultralytics.nn.tasks.DetectionModel"))
    with pytest.raises(UnknownModelError, match=r"rename it to best\.pt"):
        _ = detect_model(path)


@pytest.mark.parametrize("save", [save_torch, save_old_torch])
def test_weights_alone_are_not_taken_for_yolo(tmp_path: Path, save: Callable[[Path, object], Path]) -> None:
    path = save(tmp_path / "best.pt", OrderedDict(weight=1))
    with pytest.raises(UnknownModelError, match=r"only weights.* timm --weights ARCHITECTURE --checkpoint .*best\.pt"):
        _ = detect_model(path)


@pytest.mark.parametrize("name", ["torchvision.models.resnet.ResNet", "torch.nn.modules.container.Sequential"])
def test_another_network_is_named(tmp_path: Path, make: Callable[[str], object], name: str) -> None:
    with pytest.raises(UnknownModelError, match=f"holds {name}.*anybatch serve PRESET --weights"):
        _ = detect_model(save_torch(tmp_path / "best.pt", make(name)))


def test_torchscript_and_other_archives_are_refused(tmp_path: Path) -> None:
    script = save_torch(tmp_path / "script.pt", OrderedDict(), "best/constants.pkl")
    with zipfile.ZipFile(tmp_path / "arrays.npz", "w") as archive:
        archive.writestr("x.npy", b"")
    for path in (script, tmp_path / "arrays.npz"):
        with pytest.raises(UnknownModelError, match="not one of torch.save"):
            _ = detect_model(path)


def test_damaged_files_are_refused(tmp_path: Path) -> None:
    whole = save_torch(tmp_path / "best.pt", OrderedDict(weight=1)).read_bytes()
    _ = (tmp_path / "half.pt").write_bytes(whole[: len(whole) // 2])
    old = save_old_torch(tmp_path / "old.pt", OrderedDict(weight=1)).read_bytes()
    _ = (tmp_path / "old.pt").write_bytes(old[:40])
    for name, problem in (("half.pt", "the end of the archive is missing"), ("old.pt", "")):
        with pytest.raises(UnknownModelError, match=f"cannot be read: {problem}"):
            _ = detect_model(tmp_path / name)
    _ = (tmp_path / "empty.pt").write_bytes(b"")
    with pytest.raises(UnknownModelError, match="not recognized"):
        _ = detect_model(tmp_path / "empty.pt")


@pytest.mark.parametrize("protocol", [2, 4, 5])
@pytest.mark.parametrize(
    "compress", [bytes, zlib.compress, gzip.compress, bz2.compress, lzma.compress], ids=lambda value: value.__module__
)
def test_sklearn_is_recognized_in_a_pickle(
    tmp_path: Path, make: Callable[[str], object], compress: Callable[[bytes], bytes], protocol: int
) -> None:
    path = tmp_path / "churn.sav"
    _ = path.write_bytes(compress(pickle.dumps(make("sklearn.pipeline.Pipeline"), protocol)))
    assert detect_model(path) == Detected("sklearn", str(path), "the file holds sklearn.pipeline.Pipeline")


def test_class_of_ones_own_needs_the_suffix(tmp_path: Path, make: Callable[[str], object]) -> None:
    content = pickle.dumps(make("churn.Model"))
    for name in ("a.pkl", "a.bin"):
        _ = (tmp_path / name).write_bytes(content)
    assert detect_model(tmp_path / "a.pkl").preset == "sklearn"
    with pytest.raises(UnknownModelError, match=r"holds churn\.Model"):
        _ = detect_model(tmp_path / "a.bin")


def test_nothing_in_the_file_is_run(tmp_path: Path) -> None:
    mark = tmp_path / "mark"
    _ = (tmp_path / "a.pkl").write_bytes(pickle.dumps(Trap(mark)))
    assert detect_model(tmp_path / "a.pkl").preset == "sklearn"
    for save in (save_torch, save_old_torch):
        with pytest.raises(UnknownModelError):
            _ = detect_model(save(tmp_path / "a.pt", Trap(mark)))
    assert not mark.exists()


def test_safetensors_point_to_their_folder(tmp_path: Path) -> None:
    header = json.dumps({"x": {}}).encode()
    path = tmp_path / "model.safetensors"
    _ = path.write_bytes(len(header).to_bytes(8, "little") + header + b"numbers")
    with pytest.raises(UnknownModelError, match="only weights and does not say"):
        _ = detect_model(path)
    _ = (tmp_path / "config.json").write_text("{}")
    with pytest.raises(UnknownModelError, match=f"serve its folder: anybatch serve {tmp_path}$"):
        _ = detect_model(path)


@pytest.mark.parametrize(
    ("files", "preset"),
    [
        ({"config": {"architectures": ["BertForSequenceClassification"]}}, "transformers"),
        ({"config": {"architectures": ["BertForTokenClassification"]}}, "transformers"),
        # A classifier of pairs of sentence-transformers.
        ({"config": {"architectures": ["BertForSequenceClassification"]}, "modules": []}, "transformers"),
        ({"config": {**CLASSIFIER, "id2label": {"0": "LABEL_0"}}}, "rerank"),
        ({"config": {**CLASSIFIER, "id2label": {"0": "no", "1": "yes"}}}, "transformers"),
        ({"config": {**CLASSIFIER, "id2label": {"0": "price"}, "problem_type": "regression"}}, "transformers"),
        (
            {
                "config": {**CLASSIFIER, "id2label": {"0": "LABEL_0"}, "problem_type": "regression"},
                "config_sentence_transformers": {"model_type": "CrossEncoder"},
            },
            "rerank",
        ),
        (
            {
                "config": {"architectures": ["Qwen3ForCausalLM"]},
                "modules": [],
                "config_sentence_transformers": {"model_type": "CrossEncoder"},
            },
            "rerank",
        ),
        ({"config": {"architectures": ["BertModel"]}, "modules": []}, "embeddings"),
        ({"config": {"architecture": "resnet18", "pretrained_cfg": {}}}, "timm"),
    ],
)
def test_folder_is_recognized_by_its_configuration(tmp_path: Path, files: dict[str, object], preset: str) -> None:
    path = save_folder(tmp_path / "model", **files)
    found = detect_model(path)
    assert (found.preset, found.weights) == (preset, f"local-dir:{path}" if preset == "timm" else str(path))


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({}, "has no config.json or modules.json"),
        ({"config": []}, "has no config.json or modules.json"),
        ({"config": {"architectures": ["BertModel"]}}, "has a model BertModel"),
        ({"modules": [], "config_setfit": {}}, "is a SetFit model"),
        ({"modules": [], "config_sentence_transformers": {"model_type": "SparseEncoder"}}, "is a SparseEncoder model"),
    ],
)
def test_folder_that_no_preset_is_sure_to_fit(tmp_path: Path, files: dict[str, object], message: str) -> None:
    with pytest.raises(UnknownModelError, match=message):
        _ = detect_model(save_folder(tmp_path / "model", **files))
