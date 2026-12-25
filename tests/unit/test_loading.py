"""Finding a model by name and creating it from command-line text."""

import sys
from pathlib import Path

import pytest

from anybatch import Model
from anybatch.config import Given
from anybatch.detection import UnknownModelError
from anybatch.loading import ModelLoadError, create_model, find_model, resolve_model
from anybatch.presets import PresetError

SOURCE = """
import anybatch as ab

class First(ab.Model):
    task = "echo"
    def __init__(self, weights: str, langs: list[str] | None = None, half: bool = False, size: int = 640) -> None:
        self.options = (weights, langs, half, size)
    @ab.batched()
    def forward(self, batch: list[object]) -> list[object]:
        return batch
"""


def given(options: dict[str, str]) -> dict[str, Given]:
    return {name: Given(value, f"--{name} {value}") for name, value in options.items()}


@pytest.fixture
def model_file(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    path = tmp_path / f"model_{abs(hash(request.node.name))}.py"
    _ = path.write_text(SOURCE)
    return path


def test_class_may_be_omitted_when_it_is_the_only_one(model_file: Path) -> None:
    assert find_model(f"{model_file}").__name__ == "First"
    assert find_model(f"{model_file}:First").__name__ == "First"


def test_ambiguous_or_wrong_class_lists_the_choices(model_file: Path) -> None:
    _ = model_file.write_text(SOURCE + "\nclass Second(First):\n    pass\n")
    with pytest.raises(ModelLoadError, match="First, Second"):
        _ = find_model(str(model_file))
    with pytest.raises(ModelLoadError, match="no model class 'Third'"):
        _ = find_model(f"{model_file}:Third")


@pytest.mark.parametrize(
    "spec",
    ["missing.py", "missing.py:Model", "no_such_package", "no_such.module:Model", "./no-such-folder", "user/model"],
)
def test_missing_module_is_reported(spec: str) -> None:
    with pytest.raises(ModelLoadError):
        _ = find_model(spec)


def test_options_are_converted_by_annotation(model_file: Path) -> None:
    text = {"weights": "a.pt", "langs": "ru, en", "half": "true", "size": "320"}
    model = create_model(find_model(str(model_file)), given(text))
    assert vars(model)["options"] == ("a.pt", ["ru", "en"], True, 320)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({}, "needs --weights"),
        ({"weights": "a", "szie": "1"}, "Unknown option --szie.*--weights, --langs, --half, --size"),
        ({"weights": "a", "size": "big"}, "--size big: .*valid integer"),
    ],
)
def test_wrong_options_are_explained(model_file: Path, options: dict[str, str], message: str) -> None:
    with pytest.raises(ModelLoadError, match=message):
        _ = create_model(find_model(str(model_file)), given(options))


def test_model_without_init_takes_no_options() -> None:
    class Plain(Model):
        task = "echo"

    assert isinstance(create_model(Plain, {}), Plain)
    with pytest.raises(ModelLoadError, match="Options of the model: none"):
        _ = create_model(Plain, given({"weights": "a"}))


def test_yolo_weights_are_served_under_their_own_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("anybatch.presets.Preset.factory", lambda self: self.name)
    target = resolve_model("runs/best.pt")
    assert (target.factory, target.name, target.options) == ("yolo", "best", {"weights": "runs/best.pt"})
    assert resolve_model("easyocr").factory == "easyocr"
    assert resolve_model("churn.joblib").factory == "sklearn"
    assert resolve_model("net.onnx").factory == "onnx"


def test_file_or_folder_chooses_its_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("anybatch.presets.Preset.factory", lambda self: self.name)
    folder = tmp_path / "my.bert"
    folder.mkdir()
    _ = (folder / "config.json").write_text('{"architectures": ["BertForTokenClassification"]}')
    target = resolve_model(str(folder))
    assert (target.factory, target.name, target.options) == ("transformers", "my.bert", {"weights": str(folder)})
    assert (target.preset, target.reason) == ("transformers", "config.json names BertForTokenClassification")
    monkeypatch.chdir(folder)
    assert resolve_model(".").name == "my.bert"
    _ = Path("best.pt").write_bytes(b"not a model")
    with pytest.raises(UnknownModelError, match=r"best\.pt is in a format"):
        _ = resolve_model("best.pt")


def test_named_preset_wins_over_a_folder_with_its_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("anybatch.presets.Preset.factory", lambda self: self.name)
    monkeypatch.chdir(tmp_path)
    Path("embeddings").mkdir()
    target = resolve_model("embeddings")
    assert (target.factory, target.options, target.preset) == ("embeddings", {}, None)


def test_package_with_a_model_is_still_imported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.path", [*sys.path])
    package = Path("package_with_model")
    package.mkdir()
    _ = (package / "__init__.py").write_text(SOURCE)
    assert resolve_model("package_with_model").name == "First"


def test_missing_packages_of_a_preset_name_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(name: str) -> None:
        raise ModuleNotFoundError("No module named 'cv2'", name="cv2")

    monkeypatch.setattr("importlib.import_module", fail)
    with pytest.raises(PresetError, match=r"needs cv2; run: pip install 'anybatch\[yolo\]'"):
        _ = resolve_model("yolo")
