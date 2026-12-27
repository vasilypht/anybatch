"""What the presets for texts have in common: limits, padding, and groups by length."""

from collections.abc import Collection, Mapping, Sequence
from typing import cast

import torch
from tokenizers import Encoding, Tokenizer
from transformers import PreTrainedTokenizerBase

from anybatch.errors import InvalidInputError
from anybatch.presets.devices import new_buffer, upload

# Tokenizing a text up to this many characters takes less time than a trip to
# another thread.
SHORT_CHARACTERS = 500
# From this many tokens on, groups are a quarter as wide; see length_group().
_LONG = 128
# What tokenizers return for most models, and where to read it from an encoding.
_FIELDS = {"input_ids": "ids", "token_type_ids": "type_ids", "attention_mask": "attention_mask"}


def length_group(count: int, shortest: int = 1) -> int:
    """Group texts of similar length into batches.

    A batch is padded to its longest text. On 4 CPU cores, with texts of 1 to
    256 tokens and 64 concurrent requests, grouping lengths by powers of two
    gave 3 times more embeddings per second, although batches got half as
    large.

    From 128 tokens on, every power of two is cut into four groups. On a GPU
    a text of that length costs about as much in a batch of 4 as in one of 32,
    so padding costs more than small batches do.

    Parameters
    ----------
    count : int
        Tokens of a text.
    shortest : int
        Texts with fewer tokens than this power of two form one group.

    Returns
    -------
    int
        Number of the group; longer texts have larger ones.

    Examples
    --------
    >>> length_group(16) == length_group(31), length_group(31) == length_group(32)
    (True, False)
    >>> length_group(3, 32) == length_group(31, 32), length_group(31, 32) == length_group(32, 32)
    (True, False)
    >>> length_group(128) == length_group(159), length_group(159) == length_group(160)
    (True, False)
    """
    count = max(count, shortest - 1)
    bits = count.bit_length()
    quarter = (count >> (bits - 3)) % 4 if count >= _LONG else 0
    return 4 * bits + quarter


def copy_backend(tokenizer: PreTrainedTokenizerBase, names: Collection[str]) -> Tokenizer | None:
    """Copy the part of a tokenizer that is written in Rust.

    The Python code around it takes most of the time and holds the GIL. The
    copy never truncates, so threads can share it without a lock. Some models
    need that code: compare the tokens on :func:`samples` before using a copy.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the model.
    names : Collection[str]
        Fields the network takes.

    Returns
    -------
    Tokenizer | None
        The copy, or ``None`` if there is no such part, or it does not give
        these fields.
    """
    backend = cast(Tokenizer | None, getattr(tokenizer, "backend_tokenizer", None))
    if backend is None or not set(names) <= _FIELDS.keys():
        return None
    try:
        copy = Tokenizer.from_str(backend.to_str())
    except Exception:  # The library raises nothing narrower for parts written in Python.
        return None
    copy.no_padding()
    copy.no_truncation()
    copy.encode_special_tokens = backend.encode_special_tokens
    return copy


def read_fields(encoding: Encoding, names: Collection[str]) -> dict[str, list[int]]:
    """Take the input of a network from what a copied tokenizer returned.

    Parameters
    ----------
    encoding : Encoding
        One text.
    names : Collection[str]
        Fields the network takes, as given to :func:`copy_backend`.

    Returns
    -------
    dict[str, list[int]]
        The fields.
    """
    return {name: cast(list[int], getattr(encoding, _FIELDS[name])) for name in names}


def samples(tokenizer: PreTrainedTokenizerBase) -> list[str]:
    """List texts that show whether two ways to tokenize are equal.

    Parameters
    ----------
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the model; its special tokens are among the texts.

    Returns
    -------
    list[str]
        An empty text, spaces, capitals, several alphabets, special tokens.
    """
    special = " ".join(cast(list[str], tokenizer.all_special_tokens))
    return ["warm-up", "", "  Two  words,\n\tÜBER 42 \u4f60\u597d ", f"a {special} b"]


def pad(
    tokenizer: PreTrainedTokenizerBase,
    texts: Sequence[Mapping[str, list[int]]],
    device: torch.device,
    *,
    ahead: bool = False,
    width: int | None = None,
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
    ahead : bool
        Do not wait for the work queued on the device.
    width : int | None
        Pad to this many tokens, at least as many as the longest text has.
        ``None`` pads to the longest text.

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
        padded = tokenizer.pad(
            [dict(text) for text in texts],
            padding=True if width is None else "max_length",
            max_length=width,
            return_tensors="pt",
        )
        return {name: cast(torch.Tensor, value).to(device) for name, value in padded.items()}
    width = width or max(len(text["input_ids"]) for text in texts)
    is_left = tokenizer.padding_side == "left"
    batch = new_buffer((len(names), len(texts), width), torch.int64, ahead=ahead)
    for field, name in zip(batch.numpy(), names, strict=True):
        field.fill(cast(int, fillers[name]))
        for row, text in zip(field, texts, strict=True):
            values = text[name]
            row[width - len(values) if is_left else 0 : width if is_left else len(values)] = values
    return dict(zip(names, upload(batch, device, ahead=ahead).unbind(), strict=True))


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
