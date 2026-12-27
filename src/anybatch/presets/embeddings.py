"""Text embeddings from BERT and other models of sentence-transformers.

::

    anybatch serve embeddings --weights intfloat/multilingual-e5-small

Pooling, normalization, prompts, and the limit of tokens come with the
weights; ``--prompts`` adds prompts that the weights do not declare. The
endpoint also answers clients of OpenAI's embeddings API.
"""

import base64
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast, override

import numpy as np
import numpy.typing as npt
import torch
from pydantic import Field
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Dense, Normalize, Pooling, Transformer
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase
from transformers.utils.logging import disable_progress_bar

from anybatch.errors import InvalidInputError
from anybatch.model import Deferred, Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.compiling import CompiledNetwork
from anybatch.presets.devices import PreparesOnGpu, finish_later, resolve_device
from anybatch.presets.packing import MAX_COMPILED_TOKENS, MAX_PACKED_TEXTS, PackedNetwork, PacksTexts, can_pack
from anybatch.presets.texts import (
    SHORT_CHARACTERS,
    check_length,
    copy_backend,
    length_group,
    pad,
    read_fields,
    samples,
)

type Vector = npt.NDArray[np.float32]

# All texts under this many tokens share batches on a GPU. With sentences on an
# RTX 5060 Ti, 64 gave 16% more texts per second than 32 with 16-bit floats, and
# as many with 32-bit ones. On a CPU padding costs more, so there is no such group.
_SHORT_ON_GPU = 64
# Clients send prompts of their own, so the lengths of only so many are kept.
_MAX_PROMPT_LENGTHS = 128


class EmbeddingsParams(Params):
    """Request parameters.

    Attributes
    ----------
    dimensions : int | None
        Return only this many first numbers of the vector, scaled to length 1.
        Fits models trained for it, called Matryoshka.
    encoding_format : Literal["float", "base64"]
        A list of numbers, or base64 of little-endian 32-bit floats, which is
        what OpenAI's client asks for by default.
    prompt : str | None
        Text to put before the input, such as an instruction. An empty string
        turns off the default prompt of the model.
    prompt_name : str | None
        Prompt of the model to put before the text, such as ``query``. Not
        together with ``prompt``.
    truncate : bool
        Cut a text over the limit of the model. Without it such a text is an
        error.
    """

    dimensions: int | None = Field(None, ge=1)
    encoding_format: Literal["float", "base64"] = "float"
    prompt: str | None = None
    prompt_name: str | None = None
    truncate: bool = False


@dataclass(frozen=True, slots=True)
class _Tokens:
    """A text ready for the network.

    Attributes
    ----------
    fields : Mapping[str, list[int]]
        ``input_ids``, ``attention_mask``, and whatever else the tokenizer
        returns for each token.
    prompt_length : int | None
        Tokens of the prompt, if the model leaves them out of the average.
        ``None`` for other models, so that any prompts share a batch.
    group : int
        Texts of one group may share a batch; see :func:`length_group`. The
        same for all if batches are packed.
    """

    fields: Mapping[str, list[int]]
    prompt_length: int | None
    group: int

    def __len__(self) -> int:
        """Count the tokens.

        Returns
        -------
        int
            Their number, special ones included.
        """
        return len(self.fields["input_ids"])


def _batch_key(text: _Tokens) -> tuple[int | None, int]:
    """Group texts of similar length whose prompts are equally long.

    Parameters
    ----------
    text : _Tokens
        Item of a batch.

    Returns
    -------
    tuple[int | None, int]
        Length of the prompt, which the network takes once for a whole batch,
        and the group of the length of the text.
    """
    return text.prompt_length, text.group


class TextEmbedder(PreparesOnGpu, Model[str, EmbeddingsParams]):
    """Turns texts into vectors.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, or a folder.
    device : str
        PyTorch device, or ``"auto"``.
    half : bool
        Use 16-bit floats.
    compile : bool
        Compile the network; see :mod:`anybatch.presets.compiling`.
    prompts : Mapping[str, str] | None
        Prompts by name, added to those of the weights. The same name replaces
        the prompt of the weights.
    """

    task = "embeddings"

    def __init__(
        self, weights: str, *, device: str, half: bool, compile: bool = False, prompts: Mapping[str, str] | None = None
    ) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._half: bool = half
        self._compile: bool = compile
        self._own_prompts: dict[str, str] = dict(prompts or {})
        # Tokenizers keep the truncation setting inside, so two threads must
        # not use one with different settings.
        self._tokenizer_lock: threading.Lock = threading.Lock()
        self._shortest_group: int = _SHORT_ON_GPU if self._device.type == "cuda" else 1
        self._packed: PackedNetwork | None = None

    @override
    def load(self) -> None:
        """Load the weights and embed one text."""
        disable_progress_bar()
        network = SentenceTransformer(self._weights, device=str(self._device), prompts=self._own_prompts)
        self._network: SentenceTransformer = network.half() if self._half else network
        self._limit: int | None = network.max_seq_length
        self._prompts: Mapping[str, str | None] = network.prompts
        self._tokenizer: PreTrainedTokenizerBase = cast(PreTrainedTokenizerBase, network.tokenizer)
        self._prompt_lengths: dict[str, int | None] = {}
        self._needs_prompt_length: bool = _needs_prompt_length(network)
        self._names: tuple[str, ...] = tuple(self._preprocess("warm-up", "", truncate=False)[0])
        if not {"input_ids", "attention_mask"} <= set(self._names):
            raise PresetError(f"{self._weights} is not a transformer for text, so it cannot be served as embeddings.")
        self._backend: Tokenizer | None = self._copy_backend()
        self._compiled: CompiledNetwork | None = None
        self._size: int = len(self.forward.direct([self._tokenize("warm-up", "", truncate=True)])[0])
        if self._compile:
            self._compiled = CompiledNetwork(self._embed, self._tokenizer, self._device, self._limit)
            self._compiled.warm_up(self._tokenize("warm-up", "", truncate=True).fields)

    @batched(max_batch_size=32, max_wait_ms=0, key=_batch_key)
    def forward(self, texts: list[_Tokens]) -> Iterable[Vector] | Deferred[Vector]:
        """Embed a batch.

        Parameters
        ----------
        texts : list[_Tokens]
            Texts of similar length whose prompts are equally long.

        Returns
        -------
        Iterable[Vector] | Deferred[Vector]
            One vector for each text.
        """
        return self._embed_batch(texts)

    def _embed_batch(self, texts: list[_Tokens]) -> Iterable[Vector] | Deferred[Vector]:
        """Embed a batch in the way that is fastest for it.

        Parameters
        ----------
        texts : list[_Tokens]
            As in :meth:`forward`; of any length if batches are packed.

        Returns
        -------
        Iterable[Vector] | Deferred[Vector]
            One vector for each text.
        """
        fields = [text.fields for text in texts]
        prompt_length = texts[0].prompt_length
        with torch.inference_mode():
            vectors = None
            # The length of a prompt becomes a part of the compiled code, and
            # clients can send prompts of any length.
            if self._compiled is not None and prompt_length is None:
                max_tokens = None if self._packed is None else MAX_COMPILED_TOKENS
                vectors = self._compiled.run(fields, ahead=self._ahead, max_tokens=max_tokens)
            # One text has no padding, and preparing a row takes time.
            if vectors is None and self._packed is not None and len(texts) > 1:
                vectors = self._packed.run(fields, lambda padded: self._embed(padded, prompt_length), ahead=self._ahead)
            if vectors is None:
                vectors = self._embed(pad(self._tokenizer, fields, self._device, ahead=self._ahead), prompt_length)
            return finish_later((vectors.float(),), torch.Tensor.numpy, ahead=self._ahead)

    def _embed(self, fields: dict[str, torch.Tensor], prompt_length: int | None = None) -> torch.Tensor:
        """Run the network and the layers after it.

        Parameters
        ----------
        fields : dict[str, torch.Tensor]
            What the tokenizer returned, ``(texts, tokens)`` each.
        prompt_length : int | None
            Tokens to leave out of the average, if the model does so.

        Returns
        -------
        torch.Tensor
            Vectors, ``(texts, dimensions)``.
        """
        features: dict[str, object] = {**fields, "modality": "text"}
        if prompt_length is not None:
            features["prompt_length"] = prompt_length
        return self._network(features)["sentence_embedding"]

    @override
    async def run(self, item: str, params: EmbeddingsParams) -> dict[str, object]:
        """Embed one text.

        Parameters
        ----------
        item : str
            The text.
        params : EmbeddingsParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            The vector under ``embedding``.

        Raises
        ------
        InvalidInputError
            If the text is too long, the model has no such prompt or fewer
            dimensions, or both ``prompt`` and ``prompt_name`` are given.
        """
        if params.dimensions is not None and params.dimensions > self._size:
            raise InvalidInputError(f"dimensions: the model has only {self._size}.")
        prompt = self._choose_prompt(params)
        if self._backend is not None and len(prompt) + len(item) <= SHORT_CHARACTERS:
            tokens = self._tokenize(item, prompt, truncate=params.truncate)
        else:
            tokens = await self.offload(self._tokenize, item, prompt, truncate=params.truncate)
        self.count_tokens(len(tokens))
        vector = await self.forward(tokens)
        if params.dimensions is not None:
            vector = vector[: params.dimensions]
            vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        if params.encoding_format == "base64":
            return {"embedding": base64.b64encode(vector.astype("<f4").tobytes()).decode()}
        return {"embedding": vector}

    def _choose_prompt(self, params: EmbeddingsParams) -> str:
        """Find what to put before the text.

        Parameters
        ----------
        params : EmbeddingsParams
            Parameters of the request.

        Returns
        -------
        str
            The prompt of the request, the named one, or the default of the
            model; empty if there is none.

        Raises
        ------
        InvalidInputError
            If the model has no prompt with this name, or the request has both
            a prompt and a name.
        """
        if params.prompt is not None:
            if params.prompt_name is not None:
                raise InvalidInputError("prompt: pass either prompt or prompt_name, not both.")
            return params.prompt
        if params.prompt_name is not None and params.prompt_name not in self._prompts:
            known = ", ".join(self._prompts) or "none"
            raise InvalidInputError(f"prompt_name: the model has no prompt {params.prompt_name!r}. Known: {known}.")
        name = params.prompt_name or self._network.default_prompt_name
        return (self._prompts.get(name) if name else None) or ""

    def _tokenize(self, text: str, prompt: str, *, truncate: bool) -> _Tokens:
        """Split a text into tokens.

        Parameters
        ----------
        text : str
            The text.
        prompt : str
            What to put before it; may be empty.
        truncate : bool
            Cut a text over the limit.

        Returns
        -------
        _Tokens
            The tokens.
        """
        fields = self._encode(prompt + text) if self._backend is not None else None
        # Without a limit of its own, the model may still have one in its tokenizer.
        if fields is None or (truncate and (self._limit is None or len(fields["input_ids"]) > self._limit)):
            fields, _ = self._preprocess(text, prompt, truncate=truncate)
        count = len(fields["input_ids"])
        check_length(count, self._limit)
        prompt_length = self._measure_prompt(prompt) if self._needs_prompt_length else None
        group = length_group(count, self._shortest_group) if self._packed is None else 0
        return _Tokens(fields, prompt_length, group)

    def _preprocess(self, text: str, prompt: str, *, truncate: bool) -> tuple[Mapping[str, list[int]], int | None]:
        """Split a text into tokens the way ``SentenceTransformer.encode`` does.

        Parameters
        ----------
        text : str
            The text.
        prompt : str
            What to put before it; may be empty.
        truncate : bool
            Cut a text over the limit.

        Returns
        -------
        tuple[Mapping[str, list[int]], int | None]
            Fields for the network, and the tokens of the prompt.
        """
        # "verbose" is off because the tokenizer warns about texts over the limit.
        settings = {"text": {"truncation": "longest_first" if truncate else False, "verbose": False}}
        with self._tokenizer_lock:
            features = self._network.preprocess([text], prompt=prompt or None, processing_kwargs=settings)
            # The library remembers every prompt it has seen. With prompts from
            # clients, that would take more and more memory.
            seen = cast(object, getattr(self._network[0], "_prompt_length_mapping", None))
            if isinstance(seen, dict):
                seen.clear()
        fields = {
            key: cast(Sequence[list[int]], value.tolist())[0]
            for key, value in features.items()
            if isinstance(value, torch.Tensor)
        }
        return fields, cast(int | None, features.get("prompt_length"))

    def _encode(self, text: str) -> Mapping[str, list[int]]:
        """Split a text into tokens without the Python code around the tokenizer.

        Parameters
        ----------
        text : str
            The text with its prompt.

        Returns
        -------
        Mapping[str, list[int]]
            The same fields as from :meth:`_preprocess`, never cut.
        """
        assert self._backend is not None, "callers check it"
        return read_fields(self._backend.encode(text), self._names)

    def _measure_prompt(self, prompt: str) -> int | None:
        """Count the tokens of a prompt, remembering those of recent prompts.

        Parameters
        ----------
        prompt : str
            The prompt, or an empty string.

        Returns
        -------
        int | None
            The number, or ``None`` without a prompt.
        """
        # Several threads come here, so nothing is read back from the dictionary
        # after a check: another thread may have cleared it in between.
        try:
            return self._prompt_lengths[prompt]
        except KeyError:
            length = self._preprocess("warm-up", prompt, truncate=False)[1]
        if len(self._prompt_lengths) >= _MAX_PROMPT_LENGTHS:
            self._prompt_lengths.clear()
        self._prompt_lengths[prompt] = length
        return length

    def _copy_backend(self) -> Tokenizer | None:
        """Copy the tokenizer written in Rust, if it alone gives the right tokens.

        Returns
        -------
        Tokenizer | None
            The copy, or ``None`` if the model needs the code around it.
        """
        self._backend = copy_backend(self._tokenizer, self._names)
        if self._backend is None:
            return None
        for prompt in ("", *filter(None, self._prompts.values())):
            for sample in samples(self._tokenizer):
                if self._encode(prompt + sample) != self._preprocess(sample, prompt, truncate=False)[0]:
                    return None
        return self._backend


class PackedTextEmbedder(PacksTexts, TextEmbedder):
    """Embeds batches without padding; see :mod:`anybatch.presets.packing`.

    A class of its own because the limits of a batch belong to the class. If
    the network turns out not to support it, batches are padded.
    """

    @override
    def load(self) -> None:
        """Load the weights, and try a batch without padding."""
        super().load()
        text = self._tokenize("warm-up", "", truncate=True)
        network = cast(Transformer, self._network[0]).auto_model
        self._packed = PackedNetwork.create(
            network,
            self._tokenizer,
            self._device,
            sample=text.fields,
            compute=lambda padded: self._embed(padded, text.prompt_length),
        )

    @batched(max_batch_size=MAX_PACKED_TEXTS, max_wait_ms=0, key=_batch_key)
    @override
    def forward(self, texts: list[_Tokens]) -> Iterable[Vector] | Deferred[Vector]:
        """Embed a batch.

        Parameters
        ----------
        texts : list[_Tokens]
            Texts of any length whose prompts are equally long.

        Returns
        -------
        Iterable[Vector] | Deferred[Vector]
            One vector for each text.
        """
        return self._embed_batch(texts)


def _needs_prompt_length(network: SentenceTransformer) -> bool:
    """Tell whether vectors depend on where the prompt ends.

    Most models average the prompt with the text or take one token, so for
    them prompts of different length can share a batch.

    Parameters
    ----------
    network : SentenceTransformer
        Loaded model.

    Returns
    -------
    bool
        ``True`` if a layer leaves the prompt out, or is not one of the usual
        ones and might do so.
    """
    return any(
        not module.include_prompt
        if isinstance(module, Pooling)
        else not isinstance(module, (Transformer, Dense, Normalize))
        for module in network
    )


def create(
    weights: str,
    *,
    device: str = "auto",
    half: bool = False,
    compile: bool = False,
    packing: bool = True,
    prompts: Mapping[str, str] | None = None,
) -> TextEmbedder:
    """Create the preset.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, such as ``intfloat/multilingual-e5-small``, or a
        folder.
    device : str
        PyTorch device; ``"auto"`` takes a GPU if there is one.
    half : bool
        Use 16-bit floats.
    compile : bool
        Compile the network; see :mod:`anybatch.presets.compiling`.
    packing : bool
        Leave out the padding of batches where possible, on an NVIDIA GPU with
        `half`; see :mod:`anybatch.presets.packing`.
    prompts : Mapping[str, str] | None
        Prompts by name for the parameter ``prompt_name``, such as
        ``{"query": "query: ", "passage": "passage: "}`` for E5. Added to those
        of the weights; the same name replaces the prompt of the weights.

    Returns
    -------
    TextEmbedder
        Model, not loaded.
    """
    preset = PackedTextEmbedder if packing and can_pack(resolve_device(device), half=half) else TextEmbedder
    return preset(weights, device=device, half=half, compile=compile, prompts=prompts)
