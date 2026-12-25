"""Text embeddings, compared with ``SentenceTransformer.encode`` for each text alone.

The network is a tiny BERT with random weights, so nothing is downloaded.
"""

import asyncio
import base64

import numpy as np
import pytest
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer
from transformers import BertConfig, BertModel, BertTokenizer

from anybatch import Engine, InvalidInputError
from anybatch.presets.embeddings import create
from anybatch.presets.texts import pad

pytestmark = [pytest.mark.integration, pytest.mark.anyio]
WORDS = [
    "invoice",
    "total",
    "order",
    "goods",
    "delivery",
    "warehouse",
    "счёт",
    "товар",
    "склад",
    "query",
    "passage",
    ":",
]


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def weights(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Save a model that leaves the prompt out of the average, so its length matters."""
    folder = tmp_path_factory.mktemp("bert")
    vocabulary = folder / "vocab.txt"
    _ = vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]), encoding="utf-8")
    _ = torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(WORDS) + 5,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
    )
    BertModel(config).save_pretrained(folder / "network")
    _ = BertTokenizer(vocab_file=str(vocabulary), strip_accents=False).save_pretrained(folder / "network")
    model = SentenceTransformer(
        modules=[
            Transformer(str(folder / "network"), max_seq_length=64),
            Pooling(32, pooling_mode="mean", include_prompt=False),
            Normalize(),
        ],
        prompts={"query": "query : ", "long": "query passage passage : "},
        device="cpu",
    )
    model.save(str(folder / "model"))
    return str(folder / "model")


async def test_batch_matches_single_texts(weights: str) -> None:
    generator = np.random.default_rng(0)
    texts = [" ".join(generator.choice(WORDS, int(size))) for size in generator.integers(1, 55, 60)] + ["", "unknown"]
    prompts = [("query", "long", None)[index % 3] for index in range(len(texts))]
    async with Engine(create(weights, device="cpu")) as engine:
        results = await asyncio.gather(
            *(engine.infer(text, {"prompt_name": name}) for text, name in zip(texts, prompts, strict=True))
        )
    assert max(result.stages["forward"].largest_batch for result in results) > 2
    reference = SentenceTransformer(weights, device="cpu")
    for text, name, result in zip(texts, prompts, results, strict=True):
        assert isinstance(result.output, dict)
        expected = reference.encode(text, prompt_name=name)
        np.testing.assert_allclose(result.output["embedding"], expected, atol=1e-5)
        prompt = reference.prompts[name] if name else ""
        assert result.tokens == len(reference.tokenizer(f"{prompt}{text}")["input_ids"])


@pytest.mark.parametrize("group", [1, 32])
async def test_tokens_equal_those_of_the_library(weights: str, group: int) -> None:
    model = create(weights, device="cpu")
    model.load()
    model._shortest_group = group  # pyright: ignore[reportPrivateUsage]
    assert model._backend is not None  # pyright: ignore[reportPrivateUsage]
    reference = SentenceTransformer(weights, device="cpu")
    texts = ["", " ", "Invoice, TOTAL: 42", "счёт [SEP] товар [PAD]", "order\nquery\t:", "goods " * 40]
    for name in (None, "query", "long"):
        prompt = reference.prompts[name] if name else None
        found = [model._tokenize(text, name, truncate=False) for text in texts]  # pyright: ignore[reportPrivateUsage]
        for text, tokens in zip(texts, found, strict=True):
            expected = reference.preprocess([text], prompt=prompt)
            assert tokens.fields == {
                key: value[0].tolist() for key, value in expected.items() if isinstance(value, torch.Tensor)
            }
            assert tokens.prompt_length == expected.get("prompt_length")
        # One batch, so the short texts are padded to the longest one.
        vectors = model.forward.direct(found)
        np.testing.assert_allclose(vectors, reference.encode(texts, prompt=prompt), atol=1e-5)


@pytest.mark.parametrize("side", ["left", "right"])
def test_padding_equals_that_of_transformers(weights: str, side: str) -> None:
    tokenizer = SentenceTransformer(weights, device="cpu").tokenizer
    tokenizer.padding_side = side
    tokenizer.pad_token = "[MASK]"
    fields = [dict(tokenizer(text)) for text in ("invoice", "total order goods", "")]
    expected = tokenizer.pad(fields, return_tensors="pt")
    found = pad(tokenizer, fields, torch.device("cpu"))
    assert found.keys() == expected.keys()
    for name, value in found.items():
        assert value.tolist() == expected[name].tolist()


async def test_model_with_code_around_the_tokenizer_still_works(weights: str, monkeypatch: pytest.MonkeyPatch) -> None:
    model = create(weights, device="cpu")
    preprocess = SentenceTransformer.preprocess
    monkeypatch.setattr(
        SentenceTransformer,
        "preprocess",
        lambda self, inputs, **options: preprocess(self, [f"order {text}" for text in inputs], **options),
    )
    async with Engine(model) as engine:
        assert model._backend is None  # pyright: ignore[reportPrivateUsage]
        result = await engine.infer("invoice")
    assert isinstance(result.output, dict)
    monkeypatch.undo()
    expected = SentenceTransformer(weights, device="cpu").encode("order invoice")
    np.testing.assert_allclose(result.output["embedding"], expected, atol=1e-5)


async def test_long_text_is_refused_or_cut(weights: str) -> None:
    text = "invoice " * 100
    async with Engine(create(weights, device="cpu")) as engine:
        with pytest.raises(InvalidInputError, match="102 tokens, but the model reads at most 64"):
            _ = await engine.infer(text)
        result = await engine.infer(text, {"truncate": True})
    assert isinstance(result.output, dict)
    expected = SentenceTransformer(weights, device="cpu").encode(text)
    np.testing.assert_allclose(result.output["embedding"], expected, atol=1e-5)
    assert result.tokens == 64


async def test_dimensions_and_base64(weights: str) -> None:
    async with Engine(create(weights, device="cpu")) as engine:
        result = await engine.infer("invoice total", {"dimensions": 8, "encoding_format": "base64"})
        with pytest.raises(InvalidInputError, match="only 32"):
            _ = await engine.infer("invoice", {"dimensions": 33})
        with pytest.raises(InvalidInputError, match="no prompt 'other'. Known: .*query"):
            _ = await engine.infer("invoice", {"prompt_name": "other"})
    assert isinstance(result.output, dict)
    vector = np.frombuffer(base64.b64decode(result.output["embedding"]), "<f4")
    reference = SentenceTransformer(weights, device="cpu")
    expected = reference.encode("invoice total", truncate_dim=8, normalize_embeddings=True)
    np.testing.assert_allclose(vector, expected, atol=1e-5)
