"""Text embeddings from BERT and other models of sentence-transformers.

::

    anybatch serve embeddings --weights intfloat/multilingual-e5-small

Pooling, normalization, prompts, and the limit of tokens come with the
weights. The endpoint also answers clients of OpenAI's embeddings API.
"""

import base64
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast, override

import numpy as np
import numpy.typing as npt
import torch
from pydantic import Field
from sentence_transformers import SentenceTransformer
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase
from transformers.utils.logging import disable_progress_bar

from anybatch.errors import InvalidInputError
from anybatch.model import Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.devices import resolve_device
from anybatch.presets.texts import check_length, length_group, pad

type Vector = npt.NDArray[np.float32]

# All texts under this many tokens share batches on a GPU. With sentences on an
# RTX 5060 Ti, 64 gave 16% more texts per second than 32 with 16-bit floats, and
# as many with 32-bit ones. On a CPU padding costs more, so there is no such group.
_SHORT_ON_GPU = 64
# Tokenizing a text up to this long takes less time than a trip to another thread.
_SHORT_CHARACTERS = 500
# What tokenizers return for most models, and where to read it from an encoding.
_FIELDS = {"input_ids": "ids", "token_type_ids": "type_ids", "attention_mask": "attention_mask"}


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
    prompt_name : str | None
        Prompt of the model to put before the text, such as ``query``.
    truncate : bool
        Cut a text over the limit of the model. Without it such a text is an
        error.
    """

    dimensions: int | None = Field(None, ge=1)
    encoding_format: Literal["float", "base64"] = "float"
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
        Tokens of the prompt, which some models leave out of the average.
    group : int
        Texts of one group may share a batch; see :func:`length_group`.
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


class TextEmbedder(Model[str, EmbeddingsParams]):
    """Turns texts into vectors.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, or a folder.
    device : str
        PyTorch device, or ``"auto"``.
    half : bool
        Use 16-bit floats.
    """

    task = "embeddings"

    def __init__(self, weights: str, *, device: str, half: bool) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._half: bool = half
        # Tokenizers keep the truncation setting inside, so two threads must
        # not use one with different settings.
        self._tokenizer_lock: threading.Lock = threading.Lock()
        self._shortest_group: int = _SHORT_ON_GPU if self._device.type == "cuda" else 1

    @override
    def load(self) -> None:
        """Load the weights and embed one text."""
        disable_progress_bar()
        network = SentenceTransformer(self._weights, device=str(self._device))
        self._network: SentenceTransformer = network.half() if self._half else network
        self._limit: int | None = network.max_seq_length
        self._prompts: Mapping[str, str | None] = network.prompts
        self._tokenizer: PreTrainedTokenizerBase = cast(PreTrainedTokenizerBase, network.tokenizer)
        self._prompt_lengths: dict[str, int | None] = {}
        self._names: tuple[str, ...] = tuple(self._preprocess("warm-up", "", truncate=False)[0])
        if not {"input_ids", "attention_mask"} <= set(self._names):
            raise PresetError(f"{self._weights} is not a transformer for text, so it cannot be served as embeddings.")
        self._backend: Tokenizer | None = self._copy_backend()
        self._size: int = len(self.forward.direct([self._tokenize("warm-up", None, truncate=True)])[0])

    @batched(max_batch_size=32, max_wait_ms=0, key=_batch_key)
    def forward(self, texts: list[_Tokens]) -> list[Vector]:
        """Embed a batch.

        Parameters
        ----------
        texts : list[_Tokens]
            Texts of similar length whose prompts are equally long.

        Returns
        -------
        list[Vector]
            One vector for each text.
        """
        features: dict[str, object] = {**pad(self._tokenizer, [text.fields for text in texts], self._device)}
        if texts[0].prompt_length is not None:
            features["prompt_length"] = texts[0].prompt_length
        with torch.inference_mode():
            vectors = self._network({**features, "modality": "text"})["sentence_embedding"]
            return list(vectors.float().cpu().numpy())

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
            If the text is too long, or the model has no such prompt or fewer
            dimensions.
        """
        if params.dimensions is not None and params.dimensions > self._size:
            raise InvalidInputError(f"dimensions: the model has only {self._size}.")
        if params.prompt_name is not None and params.prompt_name not in self._prompts:
            known = ", ".join(self._prompts) or "none"
            raise InvalidInputError(f"prompt_name: the model has no prompt {params.prompt_name!r}. Known: {known}.")
        if self._backend is not None and len(item) <= _SHORT_CHARACTERS:
            tokens = self._tokenize(item, params.prompt_name, truncate=params.truncate)
        else:
            tokens = await self.offload(self._tokenize, item, params.prompt_name, truncate=params.truncate)
        self.count_tokens(len(tokens))
        vector = await self.forward(tokens)
        if params.dimensions is not None:
            vector = vector[: params.dimensions]
            vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
        if params.encoding_format == "base64":
            return {"embedding": base64.b64encode(vector.astype("<f4").tobytes()).decode()}
        return {"embedding": vector}

    def _tokenize(self, text: str, prompt_name: str | None, *, truncate: bool) -> _Tokens:
        """Split a text into tokens.

        Parameters
        ----------
        text : str
            The text.
        prompt_name : str | None
            Name of a known prompt; ``None`` takes the default of the model.
        truncate : bool
            Cut a text over the limit.

        Returns
        -------
        _Tokens
            The tokens.
        """
        name = prompt_name or self._network.default_prompt_name
        prompt = (self._prompts.get(name) if name else None) or ""
        fields = self._encode(prompt + text) if self._backend is not None else None
        # Without a limit of its own, the model may still have one in its tokenizer.
        if fields is None or (truncate and (self._limit is None or len(fields["input_ids"]) > self._limit)):
            fields, prompt_length = self._preprocess(text, prompt, truncate=truncate)
        else:
            prompt_length = self._measure_prompt(prompt)
        count = len(fields["input_ids"])
        check_length(count, self._limit)
        return _Tokens(fields, prompt_length, length_group(count, self._shortest_group))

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
        encoding = self._backend.encode(text)
        return {name: cast(list[int], getattr(encoding, _FIELDS[name])) for name in self._names}

    def _measure_prompt(self, prompt: str) -> int | None:
        """Count the tokens of a prompt; each prompt is measured once.

        Parameters
        ----------
        prompt : str
            Prompt of the model, or an empty string.

        Returns
        -------
        int | None
            The number, or ``None`` without a prompt.
        """
        if prompt not in self._prompt_lengths:
            self._prompt_lengths[prompt] = self._preprocess("warm-up", prompt, truncate=False)[1]
        return self._prompt_lengths[prompt]

    def _copy_backend(self) -> Tokenizer | None:
        """Copy the tokenizer written in Rust, if it alone gives the right tokens.

        ``SentenceTransformer.preprocess`` spends most of its time in Python,
        where it keeps the other threads waiting. The copy never truncates, so
        threads can share it without a lock.

        Returns
        -------
        Tokenizer | None
            The copy, or ``None`` if the model needs the code around it.
        """
        backend = cast(Tokenizer | None, getattr(self._tokenizer, "backend_tokenizer", None))
        if backend is None or not set(self._names) <= _FIELDS.keys():
            return None
        try:
            copy = Tokenizer.from_str(backend.to_str())
        except Exception:  # The library raises nothing narrower for parts written in Python.
            return None
        copy.no_padding()
        copy.no_truncation()
        copy.encode_special_tokens = backend.encode_special_tokens
        self._backend = copy
        special = " ".join(cast(list[str], self._tokenizer.all_special_tokens))
        samples = ("warm-up", "", "  Two  words,\n\tÜBER 42 \u4f60\u597d ", f"a {special} b")
        for prompt in ("", *filter(None, self._prompts.values())):
            for sample in samples:
                if self._encode(prompt + sample) != self._preprocess(sample, prompt, truncate=False)[0]:
                    return None
        return copy


def create(weights: str, *, device: str = "auto", half: bool = False) -> TextEmbedder:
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

    Returns
    -------
    TextEmbedder
        Model, not loaded.
    """
    return TextEmbedder(weights, device=device, half=half)
