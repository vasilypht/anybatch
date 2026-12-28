"""Batches without padding, compared with each text alone in the library.

The networks are tiny, with random weights. The attention for texts of different
length needs an NVIDIA GPU, so here a plain one stands in for it: it computes
each text by itself, as the documentation of PyTorch describes the real one.
"""

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from compiled import COMPILE_OR_NOT
from sentence_transformers import CrossEncoder, SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Pooling, Transformer
from test_rerank import save_language_model
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertForTokenClassification,
    BertModel,
    BertTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
    DistilBertModel,
    PretrainedConfig,
    PreTrainedModel,
    Qwen3Config,
    Qwen3Model,
    XLMRobertaConfig,
    XLMRobertaForSequenceClassification,
    XLMRobertaModel,
)

from anybatch import Engine
from anybatch.presets import embeddings, packing, rerank
from anybatch.presets import transformers as classifiers

pytestmark = [pytest.mark.integration, pytest.mark.anyio]
WORDS = ["invoice", "total", "order", "goods", "delivery", "warehouse", "query", "passage"]
type Pool = Literal["mean", "cls", "lasttoken"]
SIZES = {
    "vocab_size": len(WORDS) + 5,
    "hidden_size": 32,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 64,
    "max_position_embeddings": 72,
    "pad_token_id": 0,
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def rows(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Allow packing on the CPU; the list gets the number of texts of each row."""
    found: list[int] = []

    def attend_to_each_text(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        starts: torch.Tensor,
        _key_starts: torch.Tensor,
        longest: int,
        _longest_key: int,
        *,
        scale: float | None,
        window_size: tuple[int, int],
        enable_gqa: bool,
    ) -> torch.Tensor:
        lengths = starts.diff().tolist()
        assert max(lengths) == longest
        found.append(len(lengths))
        texts = zip(*(part.transpose(0, 1).split(lengths, dim=1) for part in (query, key, value)), strict=True)
        return torch.cat(
            [
                F.scaled_dot_product_attention(
                    q[None], k[None], v[None], is_causal=window_size == (-1, 0), scale=scale, enable_gqa=enable_gqa
                )[0]
                for q, k, v in texts
            ],
            dim=1,
        ).transpose(0, 1)

    def allow(_device: torch.device, *, half: bool) -> bool:
        return not half

    monkeypatch.setattr(packing, "varlen_attn", attend_to_each_text)
    monkeypatch.setattr(embeddings, "can_pack", allow)
    monkeypatch.setattr(rerank, "can_pack", allow)
    monkeypatch.setattr(classifiers, "can_pack", allow)
    return found


def save_tokenizer(folder: Path, side: str) -> None:
    vocabulary = folder / "vocab.txt"
    _ = vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]), encoding="utf-8")
    tokenizer = BertTokenizer(vocab_file=str(vocabulary), padding_side=side, model_max_length=64)
    _ = tokenizer.save_pretrained(folder)


def save_embedder(
    folder: Path, network: Callable[..., PreTrainedModel], config: PretrainedConfig, pooling: Pool, side: str
) -> str:
    _ = torch.manual_seed(0)
    network(config).save_pretrained(folder)
    save_tokenizer(folder, side)
    parts = [Transformer(str(folder), max_seq_length=64), Pooling(32, pooling_mode=pooling, include_prompt=False)]
    model = SentenceTransformer(modules=parts, prompts={"query": "query passage "}, device="cpu")
    model.save(str(folder / "model"))
    return str(folder / "model")


def some_texts(count: int) -> list[str]:
    generator = np.random.default_rng(0)
    return [" ".join(generator.choice(WORDS, int(size))) for size in generator.integers(1, 58, count)]


def sized[ConfigT: PretrainedConfig](config: Callable[..., ConfigT], **more: object) -> ConfigT:
    return config(**SIZES, **more)


DISTILBERT = DistilBertConfig(
    vocab_size=len(WORDS) + 5, dim=32, n_layers=2, n_heads=4, hidden_dim=64, max_position_embeddings=72
)
QWEN = sized(Qwen3Config, num_key_value_heads=2, head_dim=8)


@pytest.mark.parametrize(
    ("network", "config", "pooling", "side"),
    [
        pytest.param(BertModel, sized(BertConfig), "mean", "right", id="bert"),
        pytest.param(XLMRobertaModel, sized(XLMRobertaConfig), "cls", "right", id="xlm-roberta"),
        pytest.param(DistilBertModel, DISTILBERT, "mean", "right", id="distilbert"),
        pytest.param(Qwen3Model, QWEN, "lasttoken", "left", id="qwen3"),
    ],
)
async def test_embeddings_match_single_texts(
    tmp_path: Path,
    rows: list[int],
    network: Callable[..., PreTrainedModel],
    config: PretrainedConfig,
    pooling: Pool,
    side: str,
) -> None:
    weights = save_embedder(tmp_path, network, config, pooling, side)
    texts = some_texts(90)
    prompts = [("query", None)[index % 2] for index in range(len(texts))]
    async with Engine(embeddings.create(weights, device="cpu")) as engine:
        rows.clear()
        results = await asyncio.gather(
            *(engine.infer(text, {"prompt_name": name}) for text, name in zip(texts, prompts, strict=True))
        )
    assert max(rows) > 32
    reference = SentenceTransformer(weights, device="cpu")
    for text, name, result in zip(texts, prompts, results, strict=True):
        assert isinstance(result.output, dict)
        expected = reference.encode(text, prompt_name=name)
        np.testing.assert_allclose(result.output["embedding"], expected, atol=1e-5)


@pytest.mark.parametrize("compile", COMPILE_OR_NOT)
@pytest.mark.parametrize("architecture", ["bert", "xlm-roberta"])
async def test_scores_match_single_pairs(tmp_path: Path, rows: list[int], architecture: str, compile: bool) -> None:
    _ = torch.manual_seed(0)
    # Larger than usual, so that the scores of random weights differ.
    more = {"initializer_range": 1.0, "num_labels": 1}
    if architecture == "bert":
        BertForSequenceClassification(sized(BertConfig, **more)).save_pretrained(tmp_path)
    else:
        XLMRobertaForSequenceClassification(sized(XLMRobertaConfig, **more)).save_pretrained(tmp_path)
    save_tokenizer(tmp_path, "right")
    documents = some_texts(40)
    async with Engine(rerank.create(str(tmp_path), device="cpu", compile=compile)) as engine:
        rows.clear()
        many = await engine.infer(rerank.RerankInput(query="total", documents=documents))
        assert rows and set(rows) == {40}
        rows.clear()
        few = await engine.infer(rerank.RerankInput(query="total", documents=documents[:3]))
        # Three short pairs are faster compiled, and one is not packed at all.
        assert bool(rows) is not compile
        rows.clear()
        one = await engine.infer(rerank.RerankInput(query="total", documents=documents[:1]))
        assert not rows
    reference = CrossEncoder(str(tmp_path), device="cpu")
    for result, count in ((many, 40), (few, 3), (one, 1)):
        assert isinstance(result.output, dict)
        scores = {row["index"]: row["relevance_score"] for row in result.output["results"]}
        expected = [float(reference.predict([("total", document)])[0]) for document in documents[:count]]
        np.testing.assert_allclose([scores[index] for index in range(count)], expected, atol=1e-5)


@pytest.mark.parametrize("rectangle", [128 * 512, 700], ids=["one row", "several rows"])
def test_instruction_and_query_are_computed_once(
    tmp_path: Path, rows: list[int], monkeypatch: pytest.MonkeyPatch, rectangle: int
) -> None:
    monkeypatch.setattr(packing, "_MAX_RECTANGLE", rectangle)
    weights = save_language_model(tmp_path)
    documents = [text.replace("query", "find").replace("passage", ":") for text in some_texts(20)]
    documents += [documents[3], "", "total", "total order"]
    queries = ["goods " * 9 + word for word in ("total", "invoice")]
    texts = [(queries[index % 2], document) for index, document in enumerate(documents)]
    computed: list[int] = []

    def count(module: torch.nn.Module, inputs: tuple[torch.Tensor], _output: torch.Tensor) -> None:
        if isinstance(module, torch.nn.Embedding):
            computed.append(inputs[0].numel())

    model = rerank.create(weights, device="cpu")
    model.load()
    pairs = [
        pair
        for query, document in texts
        for pair in model._tokenize(  # pyright: ignore[reportPrivateUsage]
            rerank.RerankInput(query=query, documents=[document]), "find goods", truncate=True
        )
    ]
    rows.clear()
    with torch.nn.modules.module.register_module_forward_hook(count):
        scores = list(model.forward.direct(pairs))
    assert (max(rows) == len(texts)) is (rectangle > 700)
    # The instruction and the query are more than 10 tokens of each pair.
    assert sum(computed) < sum(map(len, pairs)) - 5 * len(pairs)
    reference = CrossEncoder(weights, device="cpu")
    expected = [float(reference.predict([pair])[0]) for pair in texts]
    np.testing.assert_allclose(scores, expected, atol=1e-4)
    assert np.std(expected) > 1e-3


def test_common_beginnings_are_found() -> None:
    generator = np.random.default_rng(0)
    # Two different tokens, so that many texts begin alike and some are equal.
    texts = [generator.integers(0, 2, int(size)).tolist() for size in generator.integers(1, 9, 60)]
    starts = [0, *np.cumsum([len(text) for text in texts]).tolist()]
    ids = np.concatenate(texts)
    sources, kept = packing._find_shared(ids, starts)  # pyright: ignore[reportPrivateUsage]
    beginnings = [tuple(text[: end + 1]) for text in texts for end in range(len(text))]
    # Tokens share a place exactly when everything up to them is equal.
    assert len(set(zip(sources.tolist(), beginnings, strict=True))) == len(set(beginnings)) == len(kept)
    assert sources[kept].tolist() == list(range(len(kept)))


@pytest.mark.parametrize("rectangle", [128 * 512, 300], ids=["one row", "several rows"])
@pytest.mark.parametrize("task", ["classify", "ner"])
async def test_classes_match_single_texts(
    tmp_path: Path, rows: list[int], monkeypatch: pytest.MonkeyPatch, task: str, rectangle: int
) -> None:
    monkeypatch.setattr(packing, "_MAX_RECTANGLE", rectangle)
    _ = torch.manual_seed(0)
    if task == "ner":
        network = BertForTokenClassification(sized(BertConfig, num_labels=3))
    else:
        network = DistilBertForSequenceClassification(DISTILBERT)
    network.save_pretrained(tmp_path)
    save_tokenizer(tmp_path, "right")
    model = classifiers.create(str(tmp_path), device="cpu")
    model.load()
    rows.clear()
    texts = [model._encoder.tokenize(text, truncate=False) for text in some_texts(20)]  # pyright: ignore[reportPrivateUsage]
    together = model.forward.direct(texts)
    # Two layers, so two calls for each row.
    assert (len(rows) == 2) is (rectangle > 300)
    for text, found in zip(texts, together, strict=True):
        fields = {"input_ids": torch.tensor([text.fields["input_ids"]])}
        with torch.inference_mode():
            logits = network.eval()(**fields).logits[0]
        expected = logits if task == "ner" else logits.softmax(-1)
        np.testing.assert_allclose(found, expected.numpy(), atol=1e-5)


@pytest.mark.usefixtures("rows")
async def test_unknown_network_is_padded(tmp_path: Path) -> None:
    window = {"use_sliding_window": True, "sliding_window": 4, "max_window_layers": 1}
    config = sized(Qwen3Config, num_key_value_heads=2, head_dim=8, **window)
    weights = save_embedder(tmp_path, Qwen3Model, config, "lasttoken", "left")
    model = embeddings.create(weights, device="cpu")
    texts = some_texts(12)
    async with Engine(model) as engine:
        results = await asyncio.gather(*(engine.infer(text) for text in texts))
    assert isinstance(model, embeddings.PackedTextEmbedder)
    assert model.max_batch_tokens() == 32 * 512
    reference = SentenceTransformer(weights, device="cpu")
    for text, result in zip(texts, results, strict=True):
        assert isinstance(result.output, dict)
        np.testing.assert_allclose(result.output["embedding"], reference.encode(text), atol=1e-5)


def test_missing_kernel_leaves_the_network_as_it_was(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_tensors: object, **_settings: object) -> torch.Tensor:
        raise RuntimeError("No available kernel.")

    def allow(_device: torch.device, *, half: bool) -> bool:
        return not half

    monkeypatch.setattr(packing, "varlen_attn", fail)
    monkeypatch.setattr(embeddings, "can_pack", allow)
    weights = save_embedder(tmp_path, BertModel, sized(BertConfig), "mean", "right")
    model = embeddings.create(weights, device="cpu")
    model.load()
    texts = some_texts(5)
    vectors = model.forward.direct([model._tokenize(text, "", truncate=False) for text in texts])  # pyright: ignore[reportPrivateUsage]
    np.testing.assert_allclose(np.stack(vectors), SentenceTransformer(weights, device="cpu").encode(texts), atol=1e-5)


def test_long_text_among_short_ones_is_computed_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(packing, "_MAX_RECTANGLE", 100)
    texts = [{"input_ids": [1] * size} for size in (3, 60, 4, 5, 2)]
    assert packing._split(texts) == [[1], [3, 2, 0, 4]]  # pyright: ignore[reportPrivateUsage]
    assert packing._split(texts[2:]) == [[0, 1, 2]]  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(("device", "half"), [("cpu", True), ("cuda:0", False)])
def test_packing_needs_a_gpu_and_16_bits(device: str, half: bool) -> None:
    assert not packing.can_pack(torch.device(device), half=half)
