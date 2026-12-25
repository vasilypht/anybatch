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
from transformers.utils.logging import disable_progress_bar

from anybatch.errors import InvalidInputError
from anybatch.model import Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.devices import resolve_device

type Vector = npt.NDArray[np.float32]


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
    """

    fields: Mapping[str, list[int]]
    prompt_length: int | None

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

    A batch is padded to its longest text. On 4 CPU cores, with texts of 1 to
    256 tokens and 64 concurrent requests, grouping lengths by powers of two
    gave 3 times more texts per second, although batches got half as large.

    Parameters
    ----------
    text : _Tokens
        Item of a batch.

    Returns
    -------
    tuple[int | None, int]
        Length of the prompt, which the network takes once for a whole batch,
        and the power of two that the length of the text reaches.
    """
    return text.prompt_length, len(text).bit_length()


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

    @override
    def load(self) -> None:
        """Load the weights and embed one text."""
        disable_progress_bar()
        network = SentenceTransformer(self._weights, device=str(self._device))
        self._network: SentenceTransformer = network.half() if self._half else network
        self._limit: int | None = network.max_seq_length
        self._prompts: Mapping[str, str | None] = network.prompts
        fields = network.preprocess(["warm-up"])
        if not {"input_ids", "attention_mask"} <= fields.keys():
            raise PresetError(f"{self._weights} is not a transformer for text, so it cannot be served as embeddings.")
        self._size: int = len(self.forward.direct([self._tokenize("warm-up", None, truncate=True)])[0])

    @batched(max_batch_size=32, max_wait_ms=5, key=_batch_key)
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
        features = dict(self._network.tokenizer.pad([text.fields for text in texts], return_tensors="pt"))
        features = {name: value.to(self._device) for name, value in features.items()}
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

        Raises
        ------
        InvalidInputError
            If the text is over the limit and must not be cut.
        """
        name = prompt_name or self._network.default_prompt_name
        prompt = self._prompts.get(name) if name else None
        # "verbose" is off because the tokenizer warns about texts over the limit.
        settings = {"text": {"truncation": "longest_first" if truncate else False, "verbose": False}}
        with self._tokenizer_lock:
            features = self._network.preprocess([text], prompt=prompt, processing_kwargs=settings)
        fields = {
            key: cast(Sequence[list[int]], value.tolist())[0]
            for key, value in features.items()
            if isinstance(value, torch.Tensor)
        }
        tokens = _Tokens(fields, cast(int | None, features.get("prompt_length")))
        if self._limit is not None and len(tokens) > self._limit:
            raise InvalidInputError(
                f"The text has {len(tokens)} tokens, but the model reads at most {self._limit}. "
                + "Split it, or pass truncate=true to drop the end."
            )
        return tokens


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
