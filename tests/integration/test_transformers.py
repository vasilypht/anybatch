"""Text classifiers and entity recognition, compared with the pipelines of transformers.

The networks are tiny BERTs with random weights, so nothing is downloaded.
"""

# The pipelines are too loosely typed to check here, and create() returns one of two models.
# pyright: reportArgumentType=false, reportCallIssue=false, reportIndexIssue=false, reportAttributeAccessIssue=false

import asyncio
from pathlib import Path

import numpy as np
import pytest
import torch
from compiled import COMPILE_OR_NOT, needs_compiler
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertForTokenClassification,
    BertModel,
    BertTokenizer,
    PreTrainedModel,
    pipeline,
)

from anybatch import Engine, InvalidInputError
from anybatch.presets import PresetError
from anybatch.presets.transformers import create

pytestmark = [pytest.mark.integration, pytest.mark.anyio]
WORDS = ["иван", "анна", "москва", "invoice", "total", "goods", "from", "ware", "##house", "##ов", ","]
LABELS = ["O", "B-PER", "I-PER", "B-LOC", "I-LOC"]
OTHER_LABELS = ["O", "PER", "E-PER", "B-LOC", "I-LOC"]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def save(folder: Path, network: type[PreTrainedModel], **options: object) -> str:
    vocabulary = folder / "vocab.txt"
    _ = vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]), encoding="utf-8")
    config = BertConfig(
        vocab_size=len(WORDS) + 5,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        # Larger than usual, so that random weights choose different labels.
        initializer_range=1.0,
        **options,
    )
    _ = torch.manual_seed(0)
    network(config).save_pretrained(folder)
    _ = BertTokenizer(vocab_file=str(vocabulary)).save_pretrained(folder)
    return str(folder)


def texts() -> list[str]:
    generator = np.random.default_rng(0)
    words = ["Иван", "Анна", "Иванов", "Москва", "invoice", "warehouse", "from", ",", "неизвестно"]
    return [" ".join(generator.choice(words, int(size))) for size in generator.integers(1, 30, 60)]


@pytest.mark.parametrize("compile", COMPILE_OR_NOT)
@pytest.mark.parametrize(
    ("options", "function"),
    [
        ({"num_labels": 3}, "softmax"),
        ({"num_labels": 3, "problem_type": "multi_label_classification"}, "sigmoid"),
        ({"num_labels": 1, "problem_type": "regression"}, "none"),
    ],
    ids=["one label", "many labels", "regression"],
)
async def test_classifier_matches_pipeline(
    tmp_path: Path, options: dict[str, object], function: str, compile: bool
) -> None:
    weights = save(tmp_path, BertForSequenceClassification, **options)
    async with Engine(create(weights, device="cpu", compile=compile)) as engine:
        results = await asyncio.gather(*(engine.infer(text) for text in texts()))
    assert max(result.stages["forward"].largest_batch for result in results) > 2
    reference = pipeline("text-classification", model=weights, device="cpu")
    for text, result in zip(texts(), results, strict=True):
        assert isinstance(result.output, dict)
        expected = reference(text, top_k=5)
        assert expected == reference(text, top_k=5, function_to_apply=function)
        assert [entry["label"] for entry in result.output["top"]] == [entry["label"] for entry in expected]
        scores = [entry["score"] for entry in result.output["top"]]
        np.testing.assert_allclose(scores, [entry["score"] for entry in expected], atol=1e-4)


@pytest.mark.parametrize("compile", COMPILE_OR_NOT)
@pytest.mark.parametrize("names", [LABELS, OTHER_LABELS], ids=["BIO", "other"])
async def test_entities_match_pipeline(tmp_path: Path, names: list[str], compile: bool) -> None:
    weights = save(tmp_path, BertForTokenClassification, id2label=dict(enumerate(names)))
    strategies = ["simple", "first", "average", "max"]
    chosen = [strategies[index % 4] for index in range(60)]
    async with Engine(create(weights, device="cpu", compile=compile)) as engine:
        results = await asyncio.gather(
            *(engine.infer(text, {"aggregation": name}) for text, name in zip(texts(), chosen, strict=True))
        )
    assert max(result.stages["forward"].largest_batch for result in results) > 2
    reference = pipeline("token-classification", model=weights, device="cpu")
    labels: set[object] = set()
    for text, name, result in zip(texts(), chosen, results, strict=True):
        assert isinstance(result.output, dict)
        expected = reference(text, aggregation_strategy=name)
        found = result.output["entities"]
        assert [(entity["label"], entity["start"], entity["end"]) for entity in found] == [
            (entity["entity_group"], entity["start"], entity["end"]) for entity in expected
        ]
        assert all(entity["text"] == text[entity["start"] : entity["end"]] for entity in found)
        np.testing.assert_allclose(
            [entity["score"] for entity in found], [entity["score"] for entity in expected], atol=1e-4
        )
        labels.update(entity["label"] for entity in found)
    assert labels == {"PER", "LOC"}


@pytest.mark.parametrize("group", [1, 64])
def test_tokens_equal_those_of_the_library(tmp_path: Path, group: int) -> None:
    model = create(save(tmp_path, BertForTokenClassification), device="cpu")
    model.load()
    encoder = model._encoder  # pyright: ignore[reportPrivateUsage]
    encoder._shortest_group = group  # pyright: ignore[reportPrivateUsage]
    assert encoder.is_quick("invoice")
    for text in ["", " ", "Invoice, TOTAL  warehouse", "иванов [SEP] москва [PAD]", "goods " * 40]:
        expected = encoder.tokenizer(text, return_offsets_mapping=True, return_special_tokens_mask=True)
        tokens = encoder.tokenize(text, truncate=False)
        assert tokens.offsets == expected.pop("offset_mapping")
        assert tokens.special == expected.pop("special_tokens_mask")
        assert tokens.fields == dict(expected)


@pytest.mark.parametrize("network", [BertForSequenceClassification, BertForTokenClassification])
async def test_long_text_is_refused_or_cut(tmp_path: Path, network: type[PreTrainedModel]) -> None:
    weights = save(tmp_path, network)
    async with Engine(create(weights, device="cpu")) as engine:
        with pytest.raises(InvalidInputError, match="102 tokens, but the model reads at most 64"):
            _ = await engine.infer("invoice " * 100)
        result = await engine.infer("invoice " * 100, {"truncate": True})
        same = await engine.infer("invoice " * 62)
    assert result.output == same.output
    assert result.tokens == 64


@needs_compiler
@pytest.mark.parametrize("network", [BertForSequenceClassification, BertForTokenClassification])
def test_requests_never_wait_for_the_compiler(tmp_path: Path, network: type[PreTrainedModel]) -> None:
    model = create(save(tmp_path, network), device="cpu", compile=True)
    model.load()
    # An error instead of compiling again, which would stop the server for seconds.
    with torch.compiler.set_stance("fail_on_recompile"):
        for count in (1, 3, 32):
            _ = model.forward.direct([model._encoder.tokenize("invoice total", truncate=False)] * count)  # pyright: ignore[reportPrivateUsage]


def test_weights_for_another_task_are_refused(tmp_path: Path) -> None:
    with pytest.raises(PresetError, match="but BertModel. For text embeddings"):
        _ = create(save(tmp_path, BertModel))
    with pytest.raises(PresetError, match="Cannot read the configuration"):
        _ = create(str(tmp_path / "missing"))
