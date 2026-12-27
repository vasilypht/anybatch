"""Which presets prepare the next batch ahead; no weights are loaded, and no GPU is needed."""

import pytest
import torch

from anybatch.presets.devices import PreparesOnGpu
from anybatch.presets.embeddings import TextEmbedder
from anybatch.presets.rerank import Reranker
from anybatch.presets.timm import TimmClassifier
from anybatch.presets.transformers import EntityRecognizer, TextClassifier
from anybatch.presets.yolo import YoloClassifier, YoloDetector, YoloSegmenter

pytestmark = pytest.mark.integration

IMAGES = [YoloDetector, YoloSegmenter, YoloClassifier, TimmClassifier]
TEXTS = [TextEmbedder, Reranker, TextClassifier, EntityRecognizer]


@pytest.mark.parametrize("preset", [*IMAGES, *TEXTS])
def test_default_depends_on_the_preset_and_the_operator_can_change_it(preset: type[PreparesOnGpu]) -> None:
    class OnGpu(preset):
        def __init__(self) -> None:
            self._device: torch.device = torch.device("cuda:0")

    model = OnGpu()
    assert model.set_prepare_ahead(None) is (preset in IMAGES)
    assert model.set_prepare_ahead(True)
    assert not model.set_prepare_ahead(False)


def test_cpu_never_prepares_ahead() -> None:
    model = Reranker("unused", device="cpu", half=False)
    assert not model.set_prepare_ahead(True)
