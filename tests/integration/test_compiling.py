"""Shapes of batches for compiled networks; the presets are compared with the libraries in their own tests."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from transformers import BertTokenizer

from anybatch.presets import PresetError
from anybatch.presets.compiling import CompiledNetwork

pytestmark = pytest.mark.integration


@pytest.fixture
def tokenizer(tmp_path: Path) -> BertTokenizer:
    vocabulary = tmp_path / "vocab.txt"
    _ = vocabulary.write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]), encoding="utf-8")
    return BertTokenizer(vocab_file=str(vocabulary))


def text(tokens: int) -> dict[str, list[int]]:
    return {"input_ids": [2] * tokens, "attention_mask": [1] * tokens}


def leave_as_is(network: Callable[..., object], **_options: object) -> Callable[..., object]:
    return network


@pytest.mark.parametrize(
    ("lengths", "shape"),
    [
        ([1], (2, 16)),
        ([19, 3, 7, 5, 1], (8, 32)),
        ([16] * 32, (32, 16)),
        ([65], (2, 128)),
        ([201], None),
        ([5] * 33, None),
    ],
    ids=["one text", "between shapes", "exact shape", "last shape", "too long", "too many"],
)
def test_batch_is_padded_to_the_next_shape(
    tokenizer: BertTokenizer, monkeypatch: pytest.MonkeyPatch, lengths: list[int], shape: tuple[int, int] | None
) -> None:
    monkeypatch.setattr(torch, "compile", leave_as_is)
    shapes: list[tuple[int, ...]] = []

    def count_tokens(fields: dict[str, torch.Tensor]) -> torch.Tensor:
        shapes.append(tuple(fields["input_ids"].shape))
        return fields["attention_mask"].sum(1)

    # The next width after 128 is over this limit.
    network = CompiledNetwork(count_tokens, tokenizer, torch.device("cpu"), limit=150)
    counts = network.run([text(length) for length in lengths], ahead=False)
    assert shapes == ([shape] if shape else [])
    assert (None if counts is None else counts.tolist()) == (lengths if shape else None)


def test_network_that_cannot_be_compiled_is_refused(tokenizer: BertTokenizer) -> None:
    def depend_on_values(fields: dict[str, torch.Tensor]) -> torch.Tensor:
        return fields["input_ids"] if fields["input_ids"].sum().item() > 5 else fields["attention_mask"]

    network = CompiledNetwork(depend_on_values, tokenizer, torch.device("cpu"), limit=16)
    with pytest.raises(PresetError, match="without --compile"):
        network.warm_up(text(3))
