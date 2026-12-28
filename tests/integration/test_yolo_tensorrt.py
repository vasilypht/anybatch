"""YOLO on TensorRT without a GPU: the exported file, the engines on the disk, and the memory they are given.

TensorRT is replaced by a fake that runs the same ONNX file with ONNX Runtime. Like the real one, it
gets nothing but addresses. Building real engines and their speed need a GPU.
"""

import ctypes
import math
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import pytest
import torch
from structlog.testing import capture_logs
from ultralytics import YOLO
from ultralytics.nn.modules import Detect
from ultralytics.nn.tasks import BaseModel

from anybatch.presets import PresetError
from anybatch.presets.yolo import YoloDetector, YoloSegmenter, create
from anybatch.presets.yolo_tensorrt import YoloEngine, export

pytestmark = pytest.mark.integration
CPU = torch.device("cpu")


def run(session: ort.InferenceSession, pixels: npt.NDArray[np.uint8]) -> list[npt.NDArray[np.float32]]:
    return cast(list[npt.NDArray[np.float32]], session.run(None, {"images": pixels}))


class FakeContext:
    def __init__(self, content: bytes) -> None:
        self.session = ort.InferenceSession(content)
        self.addresses: dict[str, int] = {}

    def set_input_shape(self, _name: str, shape: tuple[int, ...]) -> bool:
        self.shape = shape
        results = run(self.session, np.zeros(shape, np.uint8))
        self.shapes = {name: result.shape for name, result in zip(self.names, results, strict=True)}
        return True

    @property
    def names(self) -> list[str]:
        return [node.name for node in self.session.get_outputs()]

    def get_tensor_shape(self, name: str) -> tuple[int, ...]:
        return self.shapes[name]

    def set_tensor_address(self, name: str, address: int) -> bool:
        self.addresses[name] = address
        return True

    def execute_async_v3(self, _stream: int) -> bool:
        source = (ctypes.c_uint8 * math.prod(self.shape)).from_address(self.addresses["images"])
        pixels = np.frombuffer(source, np.uint8).reshape(self.shape)
        for name, result in zip(self.names, run(self.session, pixels), strict=True):
            _ = ctypes.memmove(self.addresses[name], np.ascontiguousarray(result).ctypes.data, result.nbytes)
        return True


class FakeTensorRT:
    """What the preset uses of the package; an engine is the ONNX file with a mark in front."""

    __version__ = "11.0"
    MARK = b"engine"

    def __init__(self) -> None:
        self.builds = 0
        self.profile: dict[str, tuple[int, ...]] = {}
        self.can_build = True
        self.Logger: Any = lambda _severity: None
        self.Logger.ERROR = 1
        self.Runtime = lambda _log: SimpleNamespace(deserialize_cuda_engine=self._load)
        self.OnnxParser = lambda network, _log: SimpleNamespace(parse=lambda model: network.append(model) or True)
        profile = SimpleNamespace(set_shape=lambda _name, **shapes: self.profile.update(shapes))
        self.Builder = lambda _log: SimpleNamespace(
            create_network=list,
            create_builder_config=lambda: SimpleNamespace(add_optimization_profile=lambda _profile: 0),
            create_optimization_profile=lambda: profile,
            build_serialized_network=self._build,
        )

    def _build(self, network: list[bytes], _config: object) -> bytes | None:
        self.builds += 1
        return self.MARK + network[0] if self.can_build else None

    def _load(self, content: bytes) -> object:
        if not content.startswith(self.MARK):
            return None
        context = FakeContext(content.removeprefix(self.MARK))
        return SimpleNamespace(create_execution_context=lambda: context, num_io_tensors=1 + len(context.names))


@pytest.fixture
def tensorrt(monkeypatch: pytest.MonkeyPatch) -> FakeTensorRT:
    fake = FakeTensorRT()
    monkeypatch.setitem(sys.modules, "tensorrt", fake)
    stream = SimpleNamespace(wait_stream=lambda _other: None, cuda_stream=0)
    for name, value in {
        "device": lambda _device: nullcontext(),
        "get_device_name": lambda _device: "Fake GPU",
        "Stream": lambda _device: stream,
        "current_stream": lambda _device: stream,
    }.items():
        monkeypatch.setattr(torch.cuda, name, value)
    return fake


def network_of(name: str, *, seed: int = 0) -> BaseModel:
    _ = torch.manual_seed(seed)
    network = YOLO(f"{name}.yaml").model
    assert isinstance(network, BaseModel)
    return network.fuse(verbose=False).eval()


def head_of(network: BaseModel) -> Detect:
    return cast(Detect, cast(torch.nn.Sequential, network.model)[-1])


def served(network: BaseModel, monkeypatch: pytest.MonkeyPatch) -> YoloDetector | YoloSegmenter:
    """The model of the preset around a network with random weights."""
    monkeypatch.setattr("anybatch.presets.yolo._load_network", lambda *_: network)
    model = (YoloSegmenter if network.task == "segment" else YoloDetector)("unused", device="cpu")
    model.load()
    return model


def pixels_of(*shape: int) -> torch.Tensor:
    return torch.randint(0, 255, shape, dtype=torch.uint8, generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("name", ["yolo11n", "yolo11n-seg", "yolo26n"])
def test_exported_network_equals_the_original_for_any_shape(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    network = network_of(name)
    compute = served(network, monkeypatch)._compute  # pyright: ignore[reportPrivateUsage]
    session = ort.InferenceSession(export(network, compute, 480))
    for shape in [(1, 3, 640, 480), (3, 3, 320, 640), (2, 3, 160, 160)]:
        pixels = pixels_of(*shape)
        with torch.inference_mode():
            rows, prototypes = compute(pixels)
        found = run(session, pixels.numpy())
        # Random weights give scores that are equal but for rounding, so the best class of a box is
        # arbitrary, and without NMS also which boxes are the best.
        columns = [4] if head_of(network).end2end else [0, 1, 2, 3, 4]
        assert found[0].shape == rows.shape
        np.testing.assert_allclose(found[0][..., columns], rows.numpy()[..., columns], atol=1e-3)
        assert len(found) == (1 if prototypes is None else 2)
        if prototypes is not None:
            np.testing.assert_allclose(found[1], prototypes.numpy(), atol=1e-5)


def test_export_leaves_the_network_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    network = network_of("yolo11n")
    compute = served(network, monkeypatch)._compute  # pyright: ignore[reportPrivateUsage]
    first = export(network, compute, 64)
    assert head_of(network).dynamic is False
    # Its engine is found on the disk by these bytes.
    assert export(network, compute, 64) == first


@pytest.mark.parametrize("name", ["yolo11n", "yolo11n-seg"])
def test_engine_gives_the_rows_of_the_network(
    name: str, tensorrt: FakeTensorRT, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    network = network_of(name)
    compute = served(network, monkeypatch)._compute  # pyright: ignore[reportPrivateUsage]
    engine = YoloEngine(network, compute, CPU, 320)
    engine.prepare("best", tmp_path)
    assert tensorrt.profile == {"min": (1, 3, 32, 32), "opt": (8, 3, 320, 224), "max": (16, 3, 320, 320)}
    plain = pixels_of(2, 3, 320, 256)
    # The same photos with another order of the values in memory, as after permute() of a decoded photo.
    turned = plain.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2)
    for pixels in (plain, turned, pixels_of(1, 3, 320, 256)):
        with torch.inference_mode():
            found, expected = engine.run(pixels), compute(pixels)
        assert found is not None
        for one, two in zip(found, expected, strict=True):
            assert (one is None) == (two is None)
            if one is not None and two is not None:
                assert one.shape == two.shape
                if one is found[0]:
                    one, two = one[..., :5], two[..., :5]
                assert torch.allclose(one, two, atol=1e-3)


def test_engine_leaves_batches_that_do_not_fit_to_the_network(
    tensorrt: FakeTensorRT, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    network = network_of("yolo11n")
    compute = served(network, monkeypatch)._compute  # pyright: ignore[reportPrivateUsage]
    engine = YoloEngine(network, compute, CPU, 64)
    engine.prepare("best", tmp_path)
    for shape in [(17, 3, 64, 64), (1, 3, 96, 64), (1, 3, 64, 48)]:
        assert engine.run(pixels_of(*shape)) is None
    assert tensorrt.builds == 1


def test_network_without_nms_needs_images_with_enough_cells(
    tensorrt: FakeTensorRT, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    network = YOLO("yolo26n.yaml").model
    assert isinstance(network, BaseModel)
    head = head_of(network)
    if not head.end2end:  # Set by the network itself in older versions, which do not let it be changed.
        head.end2end = True
    head.max_det = 300
    network = network.fuse(verbose=False).eval()
    compute = served(network, monkeypatch)._compute  # pyright: ignore[reportPrivateUsage]
    engine = YoloEngine(network, compute, CPU, 320)
    engine.prepare("best", tmp_path)
    assert tensorrt.profile["min"] == (1, 3, 128, 128)
    assert engine.run(pixels_of(1, 3, 320, 96)) is None
    rows = engine.run(pixels_of(1, 3, 128, 128))
    assert rows is not None
    assert rows[0].shape == (1, 300, 6)


def test_engine_is_built_once_for_a_network(
    tensorrt: FakeTensorRT, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def prepare(seed: int, size: int = 64) -> None:
        network = network_of("yolo11n", seed=seed)
        compute = served(network, monkeypatch)._compute  # pyright: ignore[reportPrivateUsage]
        YoloEngine(network, compute, CPU, size).prepare("best", tmp_path / "engines")

    prepare(seed=0)
    prepare(seed=0)
    assert tensorrt.builds == 1
    # Other weights under the same name, another size of images, and another TensorRT.
    prepare(seed=1)
    prepare(seed=0, size=96)
    monkeypatch.setattr(FakeTensorRT, "__version__", "11.1")
    prepare(seed=0)
    assert tensorrt.builds == 4
    files = list((tmp_path / "engines").iterdir())
    assert len(files) == 4
    # A file that TensorRT does not take is replaced.
    for file in files:
        _ = file.write_bytes(b"damaged")
    prepare(seed=0)
    prepare(seed=0)
    assert tensorrt.builds == 5


def test_server_starts_when_the_engine_cannot_be_saved(
    tensorrt: FakeTensorRT, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    network = network_of("yolo11n")
    compute = served(network, monkeypatch)._compute  # pyright: ignore[reportPrivateUsage]
    _ = (tmp_path / "file").write_text("not a folder")
    engine = YoloEngine(network, compute, CPU, 64)
    with capture_logs() as logs:
        engine.prepare("best", tmp_path / "file")
    assert "tensorrt_engine_not_saved" in [log["event"] for log in logs]
    assert engine.run(pixels_of(1, 3, 64, 64)) is not None
    assert tensorrt.builds == 1


def test_network_that_tensorrt_cannot_build_stops_the_start(
    tensorrt: FakeTensorRT, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    network = network_of("yolo11n")
    compute = served(network, monkeypatch)._compute  # pyright: ignore[reportPrivateUsage]
    tensorrt.can_build = False
    with pytest.raises(PresetError, match="Leave out --tensorrt"):
        YoloEngine(network, compute, CPU, 64).prepare("best", tmp_path)
    assert not list(tmp_path.iterdir())


def test_option_is_ignored_without_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    network = network_of("yolo11n")
    monkeypatch.setattr("anybatch.presets.yolo._load_network", lambda *_: network)
    with capture_logs() as logs:
        YoloDetector("unused", device="cpu", tensorrt=True).load()
    assert [log["event"] for log in logs] == ["tensorrt_ignored"]


def test_options_that_do_not_fit_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(PresetError, match="leave out --cuda-graphs"):
        _ = create("unused", device="cpu", tensorrt=True, cuda_graphs=True)
    monkeypatch.setattr("anybatch.presets.yolo.YOLO", lambda _weights: SimpleNamespace(task="classify"))
    with pytest.raises(PresetError, match="--tensorrt is only for detection and segmentation"):
        _ = create("unused", device="cpu", tensorrt=True)


def test_missing_package_is_named_before_the_model_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("anybatch.presets.yolo.resolve_device", lambda _name: torch.device("cuda:0"))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None if name == "tensorrt" else object())
    with pytest.raises(PresetError, match=r"anybatch\[yolo,tensorrt\]"):
        _ = create("unused", tensorrt=True)
