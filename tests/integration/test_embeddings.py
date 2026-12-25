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
