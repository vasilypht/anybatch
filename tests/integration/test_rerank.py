"""Rerankers, compared with ``CrossEncoder.predict`` for each pair alone.

The networks are tiny, with random weights, so nothing is downloaded.
"""

import asyncio
from pathlib import Path

import numpy as np
import pytest
import torch
from compiled import COMPILE_OR_NOT, needs_compiler
from sentence_transformers import CrossEncoder
from sentence_transformers.base.modules import Transformer
from sentence_transformers.cross_encoder.modules import LogitScore
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertTokenizer,
    PreTrainedTokenizerFast,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from anybatch import Engine, InvalidInputError
from anybatch.presets import PresetError
from anybatch.presets.rerank import RerankInput, create

pytestmark = [pytest.mark.integration, pytest.mark.anyio]
WORDS = ["invoice", "total", "order", "goods", "delivery", "warehouse", "счёт", "товар", "склад", "find", ":"]
CHAT = (
    "{% for m in messages %}{{ '<' + m['role'] + '> ' + m['content'] + ' ' }}{% endfor %}"
    "{% if add_generation_prompt %}<answer> {% endif %}"
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


def save_classifier(folder: Path, labels: int = 1) -> str:
    """Save a BERT with a score for a pair, like BGE."""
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
        # Larger than usual, so that the scores of random weights differ.
        initializer_range=1.0,
    )
    config.num_labels = labels
    BertForSequenceClassification(config).save_pretrained(folder)
    _ = BertTokenizer(vocab_file=str(vocabulary), strip_accents=False).save_pretrained(folder)
    return str(folder)


def save_language_model(folder: Path) -> str:
    """Save a language model that is asked for one of two words, like Qwen3-Reranker."""
    words = ["<pad>", "<unk>", "yes", "no", "<system>", "<query>", "<document>", "<answer>", *WORDS]
    tokenizer = Tokenizer(WordLevel({word: index for index, word in enumerate(words)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", unk_token="<unk>")
    fast.chat_template = CHAT
    fast.padding_side = "left"
    _ = torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=len(words),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        intermediate_size=64,
        max_position_embeddings=64,
        initializer_range=1.0,
        pad_token_id=0,
        bos_token_id=None,
        eos_token_id=None,
    )
    Qwen3ForCausalLM(config).save_pretrained(folder / "network")
    _ = fast.save_pretrained(folder / "network")
    network = Transformer(
        str(folder / "network"),
        transformer_task="text-generation",
        processing_kwargs={"chat_template": {"add_generation_prompt": True}},
    )
    model = CrossEncoder(
        modules=[network, LogitScore(true_token_id=2, false_token_id=3)],
        prompts={"search": "find goods", "bills": "find invoice"},
        default_prompt_name="search",
        device="cpu",
    )
    model.save_pretrained(str(folder / "model"))
    return str(folder / "model")


@pytest.fixture(scope="module", params=[save_classifier, save_language_model], ids=["classifier", "language model"])
def weights(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> str:
    return request.param(tmp_path_factory.mktemp("reranker"))


@pytest.mark.parametrize("compile", COMPILE_OR_NOT)
async def test_batch_matches_single_pairs(weights: str, compile: bool) -> None:
    generator = np.random.default_rng(0)
    texts = [" ".join(generator.choice(WORDS, int(size))) for size in generator.integers(1, 40, 60)] + ["", "unknown"]
    searches = [
        RerankInput(query=" ".join(generator.choice(WORDS, 3)), documents=texts[start : start + 10])
        for start in range(0, 60, 9)
    ]
    prompts = [("find счёт : ", None)[index % 2] for index in range(len(searches))]
    async with Engine(create(weights, device="cpu", compile=compile)) as engine:
        results = await asyncio.gather(
            *(engine.infer(search, {"prompt": prompt}) for search, prompt in zip(searches, prompts, strict=True))
        )
    # More than one request has: they did share batches.
    assert max(result.stages["forward"].largest_batch for result in results) > 10
    reference = CrossEncoder(weights, device="cpu")
    for search, prompt, result in zip(searches, prompts, results, strict=True):
        pairs = [(search.query, document) for document in search.documents]
        expected = np.array([reference.predict([pair], prompt=prompt)[0] for pair in pairs])
        assert isinstance(result.output, dict)
        ranking = result.output["results"]
        scores = np.array([item["relevance_score"] for item in ranking])
        assert sorted(item["index"] for item in ranking) == list(range(len(pairs)))
        assert (np.diff(scores) <= 0).all()
        np.testing.assert_allclose(scores, expected[[item["index"] for item in ranking]], atol=1e-4)
        assert expected.std() > 1e-3
        used = prompt or reference.prompts.get("search")
        tokens = [reference.preprocess([pair], prompt=used)["input_ids"].shape[1] for pair in pairs]
        assert result.tokens == sum(tokens)


@pytest.mark.parametrize("prompt", [None, "find счёт : "])
def test_tokens_equal_those_of_the_library(tmp_path: Path, prompt: str | None) -> None:
    folder = save_classifier(tmp_path)
    model = create(folder, device="cpu")
    model.load()
    assert model._backend is not None, "a classifier needs no code around the tokenizer"  # pyright: ignore[reportPrivateUsage]
    documents = ["goods", "", "  Total,\n\tорder счёт ", "a [SEP] b", "total " * 100]
    reference = CrossEncoder(folder, device="cpu")
    tokenized = model._tokenize(  # pyright: ignore[reportPrivateUsage]
        RerankInput(query="invoice", documents=documents), prompt, truncate=True
    )
    for document, pair in zip(documents, tokenized, strict=True):
        expected = reference.preprocess([("invoice", document)], prompt=prompt)
        assert {name: [values] for name, values in pair.fields.items()} == {
            name: value.tolist() for name, value in expected.items() if isinstance(value, torch.Tensor)
        }


async def test_language_model_computes_only_the_last_word(tmp_path: Path) -> None:
    model = create(save_language_model(tmp_path), device="cpu")
    shapes: list[torch.Size] = []

    def record(_module: torch.nn.Module, inputs: tuple[dict[str, torch.Tensor]]) -> None:
        shapes.append(inputs[0]["causal_logits"].shape)

    async with Engine(model) as engine:
        _ = model._network[1].register_forward_pre_hook(record)  # pyright: ignore[reportPrivateUsage]
        _ = await engine.infer(RerankInput(query="invoice", documents=["goods total", "order"]))
    assert [shape[1] for shape in shapes] == [1] * len(shapes)
    assert shapes


@needs_compiler
def test_requests_never_wait_for_the_compiler(weights: str) -> None:
    model = create(weights, device="cpu", compile=True)
    model.load()
    # An error instead of compiling again, which would stop the server for seconds.
    with torch.compiler.set_stance("fail_on_recompile"):
        for count in (1, 3, 32):
            _ = model.forward.direct(
                [*model._tokenize(RerankInput(query="goods", documents=["order"]), None, truncate=False)] * count  # pyright: ignore[reportPrivateUsage]
            )


async def test_top_n_and_documents(weights: str) -> None:
    search = RerankInput(query="invoice", documents=["goods", "invoice total", "склад"])
    async with Engine(create(weights, device="cpu")) as engine:
        everything = (await engine.infer(search)).output
        best = (await engine.infer(search, {"top_n": 2, "return_documents": True})).output
        assert (await engine.infer(search, {"top_n": 9})).output == everything
    assert isinstance(everything, dict) and isinstance(best, dict)
    assert best["results"] == [
        {**item, "document": {"text": search.documents[item["index"]]}} for item in everything["results"][:2]
    ]


async def test_long_document_is_refused_or_cut(weights: str) -> None:
    search = RerankInput(query="invoice", documents=["goods", "total " * 100])
    async with Engine(create(weights, device="cpu")) as engine:
        with pytest.raises(InvalidInputError, match=r"documents\[1\] has \d+ tokens .* at most 64"):
            _ = await engine.infer(search)
        result = await engine.infer(search, {"truncate": True})
    assert isinstance(result.output, dict)
    found = {item["index"]: item["relevance_score"] for item in result.output["results"]}
    reference = CrossEncoder(weights, device="cpu")
    for index, document in enumerate(search.documents):
        assert found[index] == pytest.approx(reference.predict([("invoice", document)])[0], abs=1e-4)


async def test_prompt_by_name(tmp_path: Path) -> None:
    weights = save_language_model(tmp_path)
    search = RerankInput(query="invoice", documents=["goods"])
    async with Engine(create(weights, device="cpu")) as engine:
        outputs = [(await engine.infer(search, {"prompt_name": name})).output for name in ("search", "bills", None)]
        with pytest.raises(InvalidInputError, match="no prompt 'other'. Known: bills, search"):
            _ = await engine.infer(search, {"prompt_name": "other"})
        with pytest.raises(InvalidInputError, match="not both"):
            _ = await engine.infer(search, {"prompt_name": "bills", "prompt": "find"})
    assert outputs[0] == outputs[2] != outputs[1]


async def test_model_with_several_scores_is_refused(tmp_path: Path) -> None:
    model = create(save_classifier(tmp_path, labels=3), device="cpu")
    with pytest.raises(PresetError, match="3 scores"):
        model.load()
