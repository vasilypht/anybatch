"""Networks for texts compiled with ``torch.compile``: the option ``--compile``.

Small models spend most of a batch starting operations from Python, one by one.
A compiled network has fewer of them, and on an NVIDIA GPU they are recorded
once into a CUDA graph and then started together.

A graph is for one shape of a batch, so batches are padded to a few shapes::

    5 texts of up to 19 tokens ──> 8 texts of 32 tokens ──> graph (8, 32) ──> first 5 results
    3 texts of 300 tokens      ──> no such shape        ──> the usual network

Long texts keep the GPU busy anyway, and padding them would cost more than
starting operations does.
"""

from collections.abc import Callable, Mapping, Sequence
from itertools import product
from typing import cast

import torch
from torch._inductor import config as inductor_config
from transformers import PreTrainedTokenizerBase

from anybatch.presets import PresetError
from anybatch.presets.texts import pad

type TextNetwork = Callable[[dict[str, torch.Tensor]], torch.Tensor]

# From 128 on, these are the limits of the groups of length_group(), so that
# rounding up adds little to what a batch is padded to anyway.
_WIDTHS = (16, 32, 64, 128, 160, 192, 224, 256)
# Not 1: PyTorch compiles a batch of one text separately, which doubles the
# start, and on a GPU two short texts take as long as one.
_SIZES = (2, 4, 8, 16, 32)
# PyTorch prepares a CUDA graph in the first run of a shape, records it in the
# second, and replays it from the third on.
_RUNS_PER_SHAPE = 3


class CompiledNetwork:
    """A network for texts, compiled for batches of a few shapes.

    Create and call it in one thread: PyTorch ties CUDA graphs to the thread
    that recorded them.

    Parameters
    ----------
    network : TextNetwork
        Takes the fields of a batch, ``(texts, tokens)`` each, and returns a
        tensor with a row for each text. Must not have parts that PyTorch
        cannot compile.
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the model; decides how to pad.
    device : torch.device
        Where the network is.
    limit : int | None
        Most tokens the model reads; batches are not padded beyond it.
    """

    def __init__(
        self, network: TextNetwork, tokenizer: PreTrainedTokenizerBase, device: torch.device, limit: int | None
    ) -> None:
        self._tokenizer: PreTrainedTokenizerBase = tokenizer
        self._device: torch.device = device
        self._widths: tuple[int, ...] = tuple(width for width in _WIDTHS if limit is None or width <= limit)
        options: dict[str, str | int | bool | Callable[..., object]] = {
            # What mode="reduce-overhead" stands for; a mode excludes other options.
            "triton.cudagraphs": True
        }
        # The shapes are few and known, so a warning about their number is noise.
        # PyTorch reads this when it records a graph, not from the options above.
        inductor_config.triton.cudagraph_dynamic_shape_warn_limit = None
        # dynamic: one compilation for all shapes instead of one for each.
        # fullgraph: an error instead of a network that is compiled only in part.
        self._network: TextNetwork = cast(
            TextNetwork, torch.compile(network, dynamic=True, fullgraph=True, options=options)
        )

    def warm_up(self, text: Mapping[str, list[int]]) -> None:
        """Compile the network and record the graphs of all shapes.

        Takes from tens of seconds to minutes. PyTorch keeps compiled code on
        the disk, so later starts are faster.

        Parameters
        ----------
        text : Mapping[str, list[int]]
            Fields of any text; cut where a shape is shorter.

        Raises
        ------
        PresetError
            If PyTorch cannot compile the network.
        """
        # The largest first, so that the smaller ones reuse its memory.
        for width, size in product(reversed(self._widths), reversed(_SIZES)):
            cut = {name: values[:width] for name, values in text.items()}
            for _ in range(_RUNS_PER_SHAPE):
                try:
                    _ = self._run([cut], size, width, ahead=False).cpu()
                except torch.OutOfMemoryError:
                    raise
                except Exception as exc:  # The compiler has no common error type.
                    raise PresetError(
                        "PyTorch cannot compile this model. Update torch, transformers, and sentence-transformers, "
                        + f"or start it without --compile. {type(exc).__name__}: {exc}"
                    ) from exc

    def run(
        self, texts: Sequence[Mapping[str, list[int]]], *, ahead: bool, max_tokens: int | None = None
    ) -> torch.Tensor | None:
        """Run the network on a batch, if there is a shape for it.

        Parameters
        ----------
        texts : Sequence[Mapping[str, list[int]]]
            Fields of each text; at least one text.
        ahead : bool
            Do not wait for the work queued on the device.
        max_tokens : int | None
            Largest shape to use, in tokens with the padding; ``None`` for any.

        Returns
        -------
        torch.Tensor | None
            A row for each text, or ``None`` if the batch is too large or its
            texts too long; run the usual network then. The next call
            overwrites the tensor, so queue its copy before that.
        """
        longest = max(len(text["input_ids"]) for text in texts)
        width = next((width for width in self._widths if width >= longest), None)
        size = next((size for size in _SIZES if size >= len(texts)), None)
        if width is None or size is None or (max_tokens is not None and size * width > max_tokens):
            return None
        return self._run(texts, size, width, ahead=ahead)

    def _run(self, texts: Sequence[Mapping[str, list[int]]], size: int, width: int, *, ahead: bool) -> torch.Tensor:
        """Run the network on a batch padded to a shape.

        Parameters
        ----------
        texts : Sequence[Mapping[str, list[int]]]
            Fields of each text; not more than `size`, none longer than `width`.
        size : int
            Rows of the batch.
        width : int
            Tokens in a row.
        ahead : bool
            Do not wait for the work queued on the device.

        Returns
        -------
        torch.Tensor
            A row for each text.
        """
        # Copies of a text rather than rows of padding, for which attention gives NaN.
        rows = [*texts, *[texts[0]] * (size - len(texts))]
        # The inputs are created in this mode too: PyTorch compiles again for tensors
        # from outside of it, and callers come with the mode on or off.
        with torch.inference_mode():
            fields = pad(self._tokenizer, rows, self._device, ahead=ahead, width=width)
            torch.compiler.cudagraph_mark_step_begin()
            return self._network(fields)[: len(texts)]
