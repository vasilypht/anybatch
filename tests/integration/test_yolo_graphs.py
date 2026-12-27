"""Which batches of YOLO get a CUDA graph. CUDA is replaced here; the graphs themselves need a GPU."""

from contextlib import nullcontext

import pytest
import torch
from structlog.testing import capture_logs
from ultralytics import YOLO
from ultralytics.nn.tasks import BaseModel

from anybatch.presets import PresetError
from anybatch.presets.yolo import YoloClassifier, YoloDetector, create
from anybatch.presets.yolo_graphs import YoloGraphs

pytestmark = pytest.mark.integration


class FakeGraph:
    """Counts replays."""

    replays = 0

    def replay(self) -> None:
        FakeGraph.replays += 1


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch) -> BaseModel:
    monkeypatch.setattr(FakeGraph, "replays", 0)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: None)
    monkeypatch.setattr(torch.cuda, "graph", lambda _graph, pool: nullcontext(pool))
    network = YOLO("yolo11n.yaml").model
    assert isinstance(network, BaseModel)
    return network.eval()


def test_graphs_are_for_recorded_shapes_only(network: BaseModel) -> None:
    graphs = YoloGraphs(network, lambda pixels: (network(pixels / 255)[0], None), torch.device("cpu"))
    graphs.record([(64, 96), (64, 64), (64, 96)])
    pixels = torch.full((5, 3, 64, 96), 7, dtype=torch.uint8)
    with torch.inference_mode():
        rows = graphs.run(pixels)
        assert rows is not None
        assert len(rows[0]) == 5
        assert FakeGraph.replays == 1
        for shape in [(17, 3, 64, 96), (5, 3, 96, 64)]:
            assert graphs.run(torch.zeros(shape, dtype=torch.uint8)) is None
    assert FakeGraph.replays == 1


def test_graph_keeps_what_it_reads_when_the_shape_changes(network: BaseModel) -> None:
    graphs = YoloGraphs(network, lambda pixels: (network(pixels / 255)[0], None), torch.device("cpu"))
    graphs.record([(64, 96), (64, 64)])
    recorded = graphs._graphs  # pyright: ignore[reportPrivateUsage]
    for height, width in [(64, 96), (64, 64)]:
        anchors, strides = recorded[2, 3, height, width].kept
        cells = sum((height // stride) * (width // stride) for stride in (8, 16, 32))
        assert isinstance(anchors, torch.Tensor)
        assert isinstance(strides, torch.Tensor)
        assert anchors.shape == (2, cells)
        assert strides.shape == (1, cells)


def test_option_is_ignored_without_a_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    network = YOLO("yolo11n.yaml").model
    assert isinstance(network, BaseModel)
    monkeypatch.setattr("anybatch.presets.yolo._load_network", lambda *_: network.eval())
    with capture_logs() as logs:
        YoloDetector("unused", device="cpu", cuda_graphs=True).load()
    assert [log["event"] for log in logs] == ["cuda_graphs_ignored"]


def test_classifier_has_no_such_option(monkeypatch: pytest.MonkeyPatch) -> None:
    class Weights:
        task = "classify"

    monkeypatch.setattr("anybatch.presets.yolo.YOLO", lambda _weights: Weights)
    assert isinstance(create("unused", device="cpu"), YoloClassifier)
    with pytest.raises(PresetError, match="only for detection and segmentation"):
        _ = create("unused", device="cpu", cuda_graphs=True)
