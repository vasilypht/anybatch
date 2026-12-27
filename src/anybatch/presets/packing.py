"""Batches of texts without padding: all texts in one row, each paying attention only to itself.

A usual batch is a rectangle, so short texts are filled up to the longest one::

    a a a a a a          one row, 11 tokens:   a a a a a a b b c c c
    b b . . . .    ──>   starts:               0           6   8     11
    c c c . . .

Without padding, texts of any length can share a batch, and attention needs no
mask, which is slower on a GPU. PyTorch has had the attention for it since 2.10,
Flash Attention inside :func:`torch.nn.attention.varlen.varlen_attn`, so there
is nothing to install. It needs an NVIDIA GPU and 16-bit floats.

Only the body of the network, its encoder or decoder, takes the row. Its output
is put back into a rectangle, so pooling and the heads of any model stay as they
are.
"""

import inspect
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from itertools import accumulate
from typing import cast

import numpy as np
import structlog
import torch
from transformers import AttentionInterface, PretrainedConfig, PreTrainedModel, PreTrainedTokenizerBase
from transformers.modeling_outputs import BaseModelOutput

from anybatch.presets.devices import new_buffer, upload

try:
    from torch.nn.attention.varlen import varlen_attn
except ImportError:  # PyTorch before 2.10.
    varlen_attn = None

_logger = structlog.get_logger(__name__)

MAX_PACKED_TEXTS = 128
"""Most texts in a batch where packing is on."""
# On an RTX 5060 Ti, 16384 was as fast for small models and up to 25% slower for
# Qwen3, and a larger batch makes its first text wait longer.
_MAX_PACKED_TOKENS = 4096
# For a network that turned out not to take a row: 32 texts of 512 tokens.
_MAX_PADDED_TOKENS = 32 * 512
# One long text among many short ones would need gigabytes for the rectangle
# after the body. 128 texts of 512 tokens still fit into one.
_MAX_RECTANGLE = 128 * 512
# Up to so many tokens, padding included, a batch of a network 384 numbers wide,
# such as multilingual-e5-small, takes as long padded as in a row: starting the
# operations takes longer than computing them. The computation grows with the
# square of the width, so for BGE and Qwen3, 1024 wide, it is 144 tokens. On an
# RTX 5060 Ti this rule cost at most 2% against the faster way for each batch.
_PADDED_TOKENS = 1024
_PADDED_WIDTH = 384
MAX_COMPILED_TOKENS = 1024
"""Batches up to this size, padding included, run faster compiled than packed.

With 8 clients and short sentences ``multilingual-e5-small`` was 67% faster
compiled and no faster packed; with 64 clients it was the other way round.
"""

_ATTENTION = "anybatch_packed"
# Others may treat positions, windows, or masks in a way that a row would break
# silently. Add one together with a test that compares it with the library.
_BODIES = frozenset({"bert", "roberta", "xlm-roberta", "distilbert", "qwen3"})


def can_pack(device: torch.device, *, half: bool) -> bool:
    """Tell whether this machine and these options allow packing.

    Parameters
    ----------
    device : torch.device
        Where the network will be.
    half : bool
        Whether it will use 16-bit floats.

    Returns
    -------
    bool
        ``False`` also if PyTorch is too old.
    """
    if varlen_attn is None or device.type != "cuda" or not half:
        return False
    return {"scale", "window_size", "enable_gqa"} <= inspect.signature(varlen_attn).parameters.keys()


def _attend(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    text_starts: torch.Tensor,
    longest_text: int,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **_settings: object,
) -> tuple[torch.Tensor, None]:
    """Compute attention inside each text of a row; called by transformers.

    Parameters
    ----------
    module : torch.nn.Module
        Attention layer.
    query : torch.Tensor
        ``(1, heads, tokens, size)``.
    key : torch.Tensor
        The same, possibly with fewer heads.
    value : torch.Tensor
        As `key`.
    attention_mask : torch.Tensor | None
        Always ``None``: transformers makes no mask for an attention it does
        not know.
    text_starts : torch.Tensor
        Where each text begins, and the end of the last one; 32-bit integers.
    longest_text : int
        Tokens of the longest text.
    scaling : float | None
        Factor of the scores; by default from the size of a head.
    is_causal : bool | None
        Whether tokens see only those before them; ``None`` asks the layer.
    **_settings : object
        Settings for training, not used.

    Returns
    -------
    tuple[torch.Tensor, None]
        ``(1, tokens, heads, size)``, and no weights.
    """
    assert varlen_attn is not None and attention_mask is None, "can_pack() checks it, and the body gets no mask"
    query, key, value = (part.transpose(1, 2)[0] for part in (query, key, value))
    causal = bool(getattr(module, "is_causal", False)) if is_causal is None else is_causal
    found = varlen_attn(
        query,
        key,
        value,
        text_starts,
        text_starts,
        longest_text,
        longest_text,
        scale=scaling,
        window_size=(-1, 0) if causal else (-1, -1),
        enable_gqa=key.shape[1] != query.shape[1],
    )
    return cast(torch.Tensor, found)[None], None


AttentionInterface.register(_ATTENTION, _attend)


class PackedNetwork:
    """Runs batches of a network for texts without padding.

    The network itself stays as it was between the calls, so a single text, or
    a compiled copy, runs the usual way. Not for several threads at a time.

    Parameters
    ----------
    network : PreTrainedModel
        The network, already on its device; :meth:`create` checks that it
        takes a row.
    tokenizer : PreTrainedTokenizerBase
        Its tokenizer; decides on which side the rectangle is padded.
    device : torch.device
        Where the network is.
    """

    def __init__(self, network: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, device: torch.device) -> None:
        self._body: PreTrainedModel = cast(PreTrainedModel, network.base_model)
        self._device: torch.device = device
        self._filler: int = cast(int | None, tokenizer.pad_token_id) or 0
        self._is_left: bool = tokenizer.padding_side == "left"
        self._first_position: int = _first_position(self._body)
        width = cast(int, self._body.config.hidden_size)
        self._max_padded_tokens: float = _PADDED_TOKENS * (_PADDED_WIDTH / width) ** 2

    @classmethod
    def create(
        cls,
        network: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        device: torch.device,
        *,
        sample: Mapping[str, list[int]],
        compute: Callable[[dict[str, torch.Tensor]], torch.Tensor],
    ) -> "PackedNetwork | None":
        """Prepare a network, if it can take a row.

        Parameters
        ----------
        network : PreTrainedModel
            The network.
        tokenizer : PreTrainedTokenizerBase
            Its tokenizer.
        device : torch.device
            Where the network is.
        sample : Mapping[str, list[int]]
            Fields of any text, to try it.
        compute : Callable[[dict[str, torch.Tensor]], torch.Tensor]
            As in :meth:`run`.

        Returns
        -------
        PackedNetwork | None
            ``None`` if the architecture is not known to work, or PyTorch has
            no kernel for it; the log says which.
        """
        reason = _why_not(cast(PreTrainedModel, network.base_model))
        if reason is None:
            packed = cls(network, tokenizer, device)
            try:
                with torch.inference_mode():
                    _ = packed.run([sample, sample], compute, ahead=False).cpu()
                return packed
            except torch.OutOfMemoryError:
                raise
            except RuntimeError as exc:
                reason = f"{type(exc).__name__}: {exc}"
        _logger.warning("packing_unavailable", reason=reason, hint="Batches are padded, as with --no-packing.")
        return None

    def pays_off(self, texts: Sequence[Mapping[str, list[int]]]) -> bool:
        """Tell whether a batch is faster in a row than with padding.

        Parameters
        ----------
        texts : Sequence[Mapping[str, list[int]]]
            Fields of each text; at least one text.

        Returns
        -------
        bool
            ``False`` for one text, which has no padding, and small batches.
        """
        longest = max(len(text["input_ids"]) for text in texts)
        return len(texts) > 1 and len(texts) * longest > self._max_padded_tokens

    def run(
        self,
        texts: Sequence[Mapping[str, list[int]]],
        compute: Callable[[dict[str, torch.Tensor]], torch.Tensor],
        *,
        ahead: bool,
    ) -> torch.Tensor:
        """Run the network on texts of any length.

        Parameters
        ----------
        texts : Sequence[Mapping[str, list[int]]]
            Fields of each text; at least one text.
        compute : Callable[[dict[str, torch.Tensor]], torch.Tensor]
            Runs the whole network on padded fields, ``(texts, tokens)`` each,
            and returns a row for each text.
        ahead : bool
            Do not wait for the work queued on the device.

        Returns
        -------
        torch.Tensor
            A row for each text, in order. If `compute` gives one for each
            token, shorter texts are padded on the side of the tokenizer.
        """
        parts = _split(texts)
        if len(parts) == 1:
            return self._run(texts, compute, ahead=ahead)
        found = [self._run([texts[index] for index in part], compute, ahead=ahead) for part in parts]
        if found[0].ndim == 3:
            # The first part has the longest text.
            missing = [found[0].shape[1] - rows.shape[1] for rows in found]
            sides = [(0, 0, more, 0) if self._is_left else (0, 0, 0, more) for more in missing]
            found = [torch.nn.functional.pad(rows, side) for rows, side in zip(found, sides, strict=True)]
        rows = torch.cat(found)
        places = torch.from_numpy(np.argsort(np.concatenate(parts)))
        return rows[upload(places, self._device, ahead=False)]

    def _run(
        self,
        texts: Sequence[Mapping[str, list[int]]],
        compute: Callable[[dict[str, torch.Tensor]], torch.Tensor],
        *,
        ahead: bool,
    ) -> torch.Tensor:
        """Run the network on one row.

        Parameters
        ----------
        texts : Sequence[Mapping[str, list[int]]]
            Fields of each text.
        compute : Callable[[dict[str, torch.Tensor]], torch.Tensor]
            As in :meth:`run`.
        ahead : bool
            Do not wait for the work queued on the device.

        Returns
        -------
        torch.Tensor
            A row for each text, in order.
        """
        lengths = [len(text["input_ids"]) for text in texts]
        starts = [0, *accumulate(lengths)]
        width = max(lengths)
        has_types = "token_type_ids" in texts[0]
        buffer = new_buffer((4 if has_types else 3, starts[-1]), torch.int64, ahead=ahead)
        values = buffer.numpy()
        for row, (text, start, length) in enumerate(zip(texts, starts, lengths, strict=False)):
            place = slice(start, start + length)
            values[0, place] = text["input_ids"]
            values[1, place] = np.arange(self._first_position, self._first_position + length)
            offset = row * width + (width - length if self._is_left else 0)
            values[2, place] = np.arange(offset, offset + length)
            if has_types:
                values[3, place] = text["token_type_ids"]
        ends = new_buffer((len(starts),), torch.int32, ahead=ahead)
        ends.numpy()[:] = starts
        ids, positions, places, *types = upload(buffer, self._device, ahead=ahead).unbind()
        row_fields: dict[str, object] = {
            "input_ids": ids[None],
            "position_ids": positions[None],
            "text_starts": upload(ends, self._device, ahead=ahead),
            "longest_text": width,
        }
        if has_types:
            row_fields["token_type_ids"] = types[0][None]
        shape = (len(texts), width)
        # For the layers after the body: heads look for the last token in both.
        padded = {
            "input_ids": _put_back(ids, places, shape, self._filler),
            "attention_mask": _put_back(torch.ones_like(ids), places, shape, 0),
        }
        with self._taking_a_row(row_fields, places, shape):
            return compute(padded)

    @contextmanager
    def _taking_a_row(
        self, row_fields: Mapping[str, object], places: torch.Tensor, shape: tuple[int, int]
    ) -> Generator[None, None, None]:
        """Let the body compute a row instead of the rectangle it is called with.

        Parameters
        ----------
        row_fields : Mapping[str, object]
            Arguments of the body.
        places : torch.Tensor
            Index of each token in the rectangle.
        shape : tuple[int, int]
            Texts and tokens of the rectangle.

        Yields
        ------
        None
            While the network can be called.
        """
        body = self._body
        usual = body.forward
        config = cast(PretrainedConfig, body.config)
        attention = cast(str, config._attn_implementation)  # pyright: ignore[reportPrivateUsage]

        def forward(*_fields: object, **settings: object) -> BaseModelOutput:
            """Stand in for the body.

            Parameters
            ----------
            *_fields : object
                Padded fields, not used.
            **settings : object
                The same by name, and settings, of which one matters.

            Returns
            -------
            BaseModelOutput
                Output of the body with its last states in a rectangle.
            """
            cache = {"use_cache": False} if "use_cache" in settings else {}
            output = cast(BaseModelOutput, usual(**row_fields, **cache))
            assert output.last_hidden_state is not None, "a body always returns it"
            states = _put_back(output.last_hidden_state[0], places, shape, 0)
            output.last_hidden_state = cast(torch.FloatTensor, states)
            pooler = cast(Callable[[torch.Tensor], torch.Tensor] | None, getattr(body, "pooler", None))
            if pooler is not None:
                # The one from the row belongs to its first text.
                output["pooler_output"] = pooler(states)
            return output

        body.forward = forward
        config._attn_implementation = _ATTENTION  # pyright: ignore[reportPrivateUsage]
        try:
            yield
        finally:
            # Removes the stand-in; the method of the class shows again.
            del body.forward
            config._attn_implementation = attention  # pyright: ignore[reportPrivateUsage]


class PacksTexts:
    """Base of the presets that may put the texts of a batch into one row.

    Implements :class:`anybatch.model.LimitsTokens`.
    """

    _packed: PackedNetwork | None = None

    def max_batch_tokens(self) -> int:
        """Limit the tokens of a batch; see :class:`anybatch.model.LimitsTokens`.

        Returns
        -------
        int
            Tokens, without padding.
        """
        return _MAX_PADDED_TOKENS if self._packed is None else _MAX_PACKED_TOKENS


def _why_not(body: PreTrainedModel) -> str | None:
    """Find out why a body cannot take a row.

    Parameters
    ----------
    body : PreTrainedModel
        Encoder or decoder of a network.

    Returns
    -------
    str | None
        The reason, or ``None`` if it can.
    """
    config = cast(PretrainedConfig, body.config)
    if config.model_type not in _BODIES or not type(body).__module__.startswith("transformers."):
        return f"{type(body).__name__} has not been tested with it"
    if "forward" in vars(body):
        return "another library has replaced its forward method"
    layers = cast(Sequence[str] | None, getattr(config, "layer_types", None)) or ()
    if set(layers) - {"full_attention"}:
        return "some layers see only a part of the text"
    if getattr(config, "output_hidden_states", False) or getattr(config, "output_attentions", False):
        return "the model uses the output of all layers"
    return None


def _first_position(body: PreTrainedModel) -> int:
    """Find the number of the first position of a text.

    Parameters
    ----------
    body : PreTrainedModel
        Encoder or decoder of a network.

    Returns
    -------
    int
        0, or for RoBERTa and its relatives the one after the padding token.
    """
    embeddings = getattr(body, "embeddings", None)
    filler = cast(object, getattr(embeddings, "padding_idx", None))
    return filler + 1 if isinstance(filler, int) else 0


def _put_back(row: torch.Tensor, places: torch.Tensor, shape: tuple[int, int], filler: int) -> torch.Tensor:
    """Turn a row into a rectangle.

    Parameters
    ----------
    row : torch.Tensor
        ``(tokens, ...)``.
    places : torch.Tensor
        Index of each token in the rectangle, counted along its rows.
    shape : tuple[int, int]
        Texts and tokens of the rectangle.
    filler : int
        Value of the padding.

    Returns
    -------
    torch.Tensor
        ``(texts, tokens, ...)``.
    """
    flat = row.new_full((shape[0] * shape[1], *row.shape[1:]), filler)
    flat[places] = row
    return flat.view(*shape, *row.shape[1:])


def _split(texts: Sequence[Mapping[str, list[int]]]) -> list[list[int]]:
    """Divide texts so that no part needs too large a rectangle.

    Parameters
    ----------
    texts : Sequence[Mapping[str, list[int]]]
        Fields of each text; at least one text.

    Returns
    -------
    list[list[int]]
        Indices of the texts of each part. One part in the order of `texts` if
        it fits, otherwise several with the longest texts first.
    """
    lengths = [len(text["input_ids"]) for text in texts]
    if len(texts) * max(lengths) <= _MAX_RECTANGLE:
        return [list(range(len(texts)))]
    parts: list[list[int]] = []
    for index in sorted(range(len(texts)), key=lambda index: -lengths[index]):
        # The first text of a part is its longest.
        if parts and (len(parts[-1]) + 1) * lengths[parts[-1][0]] <= _MAX_RECTANGLE:
            parts[-1].append(index)
        else:
            parts.append([index])
    return parts
