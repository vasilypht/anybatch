"""What the presets for texts have in common: limits, padding, and groups by length."""

from collections.abc import Mapping, Sequence
from typing import cast

import numpy as np
import torch
from transformers import PreTrainedTokenizerBase

from anybatch.errors import InvalidInputError


def length_group(count: int, shortest: int = 1) -> int:
    """Group texts of similar length into batches.

    A batch is padded to its longest text. On 4 CPU cores, with texts of 1 to
    256 tokens and 64 concurrent requests, grouping lengths by powers of two
    gave 3 times more embeddings per second, although batches got half as
    large.

    Parameters
    ----------
    count : int
        Tokens of a text.
    shortest : int
        Texts with fewer tokens than this power of two form one group.

    Returns
    -------
    int
        The power of two that the length reaches.

    Examples
    --------
    >>> length_group(16) == length_group(31), length_group(31) == length_group(32)
    (True, False)
    >>> length_group(3, 32) == length_group(31, 32), length_group(31, 32) == length_group(32, 32)
    (True, False)
    """
    return max(count, shortest - 1).bit_length()


def pad(
    tokenizer: PreTrainedTokenizerBase, texts: Sequence[Mapping[str, list[int]]], device: torch.device
) -> dict[str, torch.Tensor]:
    """Join tokenized texts into a batch.

    Gives what ``tokenizer.pad`` does, but holds the GIL for less time and
    copies all fields to the device at once.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the model; decides the side and the values to pad with.
    texts : Sequence[Mapping[str, list[int]]]
        Fields of each text, such as ``input_ids``; at least one text.
    device : torch.device
        Where to put the batch.

    Returns
    -------
    dict[str, torch.Tensor]
        Each field for all texts, ``(texts, tokens)``.
    """
    fillers = {
        "input_ids": cast(int | None, tokenizer.pad_token_id),
        "token_type_ids": cast(int, tokenizer.pad_token_type_id),
        "attention_mask": 0,
    }
    names = list(texts[0])
    if fillers["input_ids"] is None or not set(names) <= fillers.keys():
        padded = tokenizer.pad([dict(text) for text in texts], return_tensors="pt")
        return {name: cast(torch.Tensor, value).to(device) for name, value in padded.items()}
    width = max(len(text["input_ids"]) for text in texts)
    is_left = tokenizer.padding_side == "left"
    batch = np.empty((len(names), len(texts), width), dtype=np.int64)
    for field, name in zip(batch, names, strict=True):
        field.fill(cast(int, fillers[name]))
        for row, text in zip(field, texts, strict=True):
            values = text[name]
            row[width - len(values) if is_left else 0 : width if is_left else len(values)] = values
    return dict(zip(names, torch.from_numpy(batch).to(device).unbind(), strict=True))


def check_length(count: int, limit: int | None) -> None:
    """Refuse a text that the model cannot read in full.

    Parameters
    ----------
    count : int
        Tokens of the text.
    limit : int | None
        Most tokens the model reads; ``None`` for no limit.

    Raises
    ------
    InvalidInputError
        If the text is over the limit.
    """
    if limit is not None and count > limit:
        raise InvalidInputError(
            f"The text has {count} tokens, but the model reads at most {limit}. "
            + "Split it, or pass truncate=true to drop the end."
        )
