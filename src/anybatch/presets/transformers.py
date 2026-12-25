"""Text classifiers and entity recognition with BERT-like models of transformers.

::

    anybatch serve transformers --weights distilbert/distilbert-base-uncased-finetuned-sst-2-english

The weights say what they were trained for, and with it which endpoint they
get: ``/v1/classify`` for a class of the whole text, ``/v1/ner`` for entities
in it.
"""

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast, override

import numpy as np
import numpy.typing as npt
import torch
from pydantic import Field
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    TokenClassificationPipeline,
)
from transformers.pipelines.token_classification import AggregationStrategy
from transformers.utils.logging import disable_progress_bar

from anybatch.model import Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.classification import ClassifyParams, describe_classes
from anybatch.presets.devices import resolve_device
from anybatch.presets.texts import check_length, length_group

type Logits = npt.NDArray[np.float32]


class TextClassifyParams(ClassifyParams):
    """Parameters of a text classification request.

    Attributes
    ----------
    truncate : bool
        Cut a text over the limit of the model. Without it such a text is an
        error.
    """

    truncate: bool = False


class NerParams(Params):
    """Parameters of an entity recognition request.

    Attributes
    ----------
    aggregation : Literal["simple", "first", "average", "max"]
        How to join tokens into entities; the strategies of transformers.
        ``simple`` joins neighbors with the same label and may split a word.
        The others give each word one label: that of its first token, of the
        average over its tokens, or of its surest token.
    truncate : bool
        Cut a text over the limit of the model. Without it such a text is an
        error.
    """

    aggregation: Literal["simple", "first", "average", "max"] = Field(
        "simple", description="How to join tokens into entities."
    )
    truncate: bool = False


@dataclass(frozen=True, slots=True)
class _Tokens:
    """A text ready for the network.

    Attributes
    ----------
    fields : Mapping[str, list[int]]
        What the network takes: ``input_ids``, ``attention_mask``, and so on.
    special : list[int]
        1 for tokens such as ``[CLS]``, which are not part of the text.
    offsets : list[tuple[int, int]]
        Where each token starts and ends in the text.
    """

    fields: Mapping[str, list[int]]
    special: list[int]
    offsets: list[tuple[int, int]]

    def __len__(self) -> int:
        """Count the tokens.

        Returns
        -------
        int
            Their number, special ones included.
        """
        return len(self.fields["input_ids"])


def _batch_key(text: _Tokens) -> int:
    """Group texts of similar length.

    Parameters
    ----------
    text : _Tokens
        Item of a batch.

    Returns
    -------
    int
        Group of its length.
    """
    return length_group(len(text))


class _Encoder:
    """Tokenizer and network of either task, without a task of its own.

    Parameters
    ----------
    network : PreTrainedModel
        Network with a classification head.
    tokenizer : PreTrainedTokenizerBase
        Its tokenizer.
    device : torch.device
        Where to run the network.
    half : bool
        Use 16-bit floats.

    Attributes
    ----------
    network : PreTrainedModel
        The network, on its device.
    tokenizer : PreTrainedTokenizerBase
        Its tokenizer; use it only while holding `lock`.
    lock : threading.Lock
        Tokenizers keep the truncation setting inside, so two threads must not
        use one at the same time.
    """

    def __init__(
        self, network: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, device: torch.device, *, half: bool
    ) -> None:
        # Typed as a function that only takes the model itself, because of a decorator.
        module = cast(torch.nn.Module, network.eval())
        _ = module.to(device, torch.float16) if half else module.to(device)
        self.network: PreTrainedModel = network
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.lock: threading.Lock = threading.Lock()
        self._device: torch.device = device
        self._limit: int | None = _token_limit(network, tokenizer)

    def tokenize(self, text: str, *, truncate: bool) -> _Tokens:
        """Split a text into tokens.

        Parameters
        ----------
        text : str
            The text.
        truncate : bool
            Cut a text over the limit.

        Returns
        -------
        _Tokens
            The tokens.
        """
        with self.lock:
            # "verbose" is off because the tokenizer warns about texts over the limit.
            encoded = self.tokenizer(
                text,
                truncation=truncate and self._limit is not None,
                max_length=self._limit if truncate else None,
                return_special_tokens_mask=True,
                return_offsets_mapping=True,
                verbose=False,
            )
        fields = dict(encoded)
        special = cast(list[int], fields.pop("special_tokens_mask"))
        offsets = cast(list[tuple[int, int]], fields.pop("offset_mapping"))
        tokens = _Tokens(cast(dict[str, list[int]], fields), special, offsets)
        check_length(len(tokens), self._limit)
        return tokens

    def run(self, texts: Sequence[_Tokens]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the network on a batch.

        Parameters
        ----------
        texts : Sequence[_Tokens]
            Texts; shorter ones are padded.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Logits as 32-bit floats, and the attention mask, both on the CPU.
        """
        padded = self.tokenizer.pad([dict(text.fields) for text in texts], return_tensors="pt")
        fields = {name: cast(torch.Tensor, value) for name, value in padded.items()}
        with torch.inference_mode():
            outputs = self.network(**{name: value.to(self._device) for name, value in fields.items()})
            return outputs.logits.float().cpu(), fields["attention_mask"]


class TextClassifier(Model[str, TextClassifyParams]):
    """Classifies texts.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, or a folder.
    device : str
        PyTorch device, or ``"auto"``.
    half : bool
        Use 16-bit floats.
    """

    task = "classify"

    def __init__(self, weights: str, *, device: str, half: bool) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._half: bool = half

    @override
    def load(self) -> None:
        """Load the weights and classify two texts."""
        disable_progress_bar()
        network = AutoModelForSequenceClassification.from_pretrained(self._weights)
        self._encoder: _Encoder = _Encoder(network, _load_tokenizer(self._weights), self._device, half=self._half)
        config = network.config
        self._names: list[str] = [str(config.id2label[index]) for index in range(config.num_labels)]
        # The choice that the pipeline of transformers makes.
        self._activation: Literal["none", "sigmoid", "softmax"] = "softmax"
        if config.problem_type == "regression":
            self._activation = "none"
        elif config.problem_type == "multi_label_classification" or config.num_labels == 1:
            self._activation = "sigmoid"
        _ = self.forward.direct([self._encoder.tokenize(text, truncate=True) for text in ("warm-up", "a longer one")])

    @batched(max_batch_size=32, max_wait_ms=5, key=_batch_key)
    def forward(self, texts: list[_Tokens]) -> list[Logits]:
        """Score the classes for a batch.

        Parameters
        ----------
        texts : list[_Tokens]
            Texts of similar length.

        Returns
        -------
        list[Logits]
            Score of every class for each text: probabilities, unless the
            model was trained for regression.
        """
        logits, _ = self._encoder.run(texts)
        if self._activation == "softmax":
            logits = logits.softmax(-1)
        elif self._activation == "sigmoid":
            logits = logits.sigmoid()
        return list(logits.numpy())

    @override
    async def run(self, item: str, params: TextClassifyParams) -> dict[str, object]:
        """Classify one text.

        Parameters
        ----------
        item : str
            The text.
        params : TextClassifyParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            The best class, and the runners-up under ``top``.
        """
        tokens = await self.offload(self._encoder.tokenize, item, truncate=params.truncate)
        self.count_tokens(len(tokens))
        return describe_classes(await self.forward(tokens), self._names, params)


class EntityRecognizer(Model[str, NerParams]):
    """Finds names, places, and other entities in texts.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, or a folder.
    device : str
        PyTorch device, or ``"auto"``.
    half : bool
        Use 16-bit floats.
    """

    task = "ner"

    def __init__(self, weights: str, *, device: str, half: bool) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._half: bool = half

    @override
    def load(self) -> None:
        """Load the weights and label two texts."""
        disable_progress_bar()
        network = AutoModelForTokenClassification.from_pretrained(self._weights)
        tokenizer = _load_tokenizer(self._weights)
        self._encoder: _Encoder = _Encoder(network, tokenizer, self._device, half=self._half)
        # Used only to join tokens into entities.
        self._pipeline: TokenClassificationPipeline = TokenClassificationPipeline(
            model=network, tokenizer=tokenizer, device=self._device
        )
        _ = self.forward.direct([self._encoder.tokenize(text, truncate=True) for text in ("warm-up", "a longer one")])

    @batched(max_batch_size=32, max_wait_ms=5, key=_batch_key)
    def forward(self, texts: list[_Tokens]) -> list[torch.Tensor]:
        """Score the labels of every token in a batch.

        Parameters
        ----------
        texts : list[_Tokens]
            Texts of similar length.

        Returns
        -------
        list[torch.Tensor]
            Logits by token and label for each text, without padding.
        """
        logits, mask = self._encoder.run(texts)
        return [scores[kept] for scores, kept in zip(logits, mask.bool(), strict=True)]

    @override
    async def run(self, item: str, params: NerParams) -> dict[str, object]:
        """Find the entities of one text.

        Parameters
        ----------
        item : str
            The text.
        params : NerParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            The ``entities`` in the order of the text.
        """
        tokens = await self.offload(self._encoder.tokenize, item, truncate=params.truncate)
        self.count_tokens(len(tokens))
        logits = await self.forward(tokens)
        return {"entities": await self.offload(self._join, item, tokens, logits, params.aggregation)}

    def _join(self, text: str, tokens: _Tokens, logits: torch.Tensor, aggregation: str) -> list[dict[str, object]]:
        """Join labelled tokens into entities.

        Parameters
        ----------
        text : str
            The text.
        tokens : _Tokens
            Its tokens.
        logits : torch.Tensor
            Scores by token and label.
        aggregation : str
            Strategy of transformers.

        Returns
        -------
        list[dict[str, object]]
            Label, score, text, and position of each entity.
        """
        outputs = {
            "logits": logits[None],
            "input_ids": torch.tensor([tokens.fields["input_ids"]]),
            "special_tokens_mask": torch.tensor([tokens.special]),
            "offset_mapping": [tokens.offsets],
            "sentence": text,
        }
        with self._encoder.lock:
            found = self._pipeline.postprocess([outputs], aggregation_strategy=AggregationStrategy(aggregation))
        entities: list[dict[str, object]] = []
        for entity in cast(list[dict[str, object]], found):
            start, end = cast(int, entity["start"]), cast(int, entity["end"])
            # Some tokenizers count the space before a word as part of it.
            start += len(text[start:end]) - len(text[start:end].lstrip())
            score = round(float(cast(float, entity["score"])), 4)
            entities.append(
                {"label": entity["entity_group"], "score": score, "text": text[start:end], "start": start, "end": end}
            )
        return entities


def create(weights: str, *, device: str = "auto", half: bool = False) -> TextClassifier | EntityRecognizer:
    """Create the preset.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, or a folder.
    device : str
        PyTorch device; ``"auto"`` takes a GPU if there is one.
    half : bool
        Use 16-bit floats.

    Returns
    -------
    TextClassifier | EntityRecognizer
        Model for the task of the weights, not loaded.

    Raises
    ------
    PresetError
        If the weights cannot be read or are for another task.
    """
    try:
        config = AutoConfig.from_pretrained(weights)
    except (OSError, ValueError) as exc:
        raise PresetError(f"Cannot read the configuration of {weights}: {exc}") from exc
    architecture = next(iter(config.architectures or ()), "unknown")
    if architecture.endswith("ForSequenceClassification"):
        return TextClassifier(weights, device=device, half=half)
    if architecture.endswith("ForTokenClassification"):
        return EntityRecognizer(weights, device=device, half=half)
    raise PresetError(
        f"{weights} is neither a text classifier nor a model for entities, but {architecture}. "
        + "For text embeddings, use the preset 'embeddings'."
    )


def _load_tokenizer(weights: str) -> PreTrainedTokenizerBase:
    """Load the tokenizer of a model.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, or a folder.

    Returns
    -------
    PreTrainedTokenizerBase
        The tokenizer.

    Raises
    ------
    PresetError
        If it cannot tell where a token is in the text.
    """
    tokenizer = AutoTokenizer.from_pretrained(weights)
    if not tokenizer.is_fast:
        raise PresetError(f"The tokenizer of {weights} does not give positions; only fast tokenizers are supported.")
    return tokenizer


def _token_limit(network: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> int | None:
    """Find how many tokens a network can read.

    Parameters
    ----------
    network : PreTrainedModel
        The network.
    tokenizer : PreTrainedTokenizerBase
        Its tokenizer. If its files name no limit, it reports a huge one.

    Returns
    -------
    int | None
        The limit with special tokens, or ``None`` if there is none.
    """
    positions = cast(int | None, getattr(network.config, "max_position_embeddings", None))
    if positions is None:
        return tokenizer.model_max_length if tokenizer.model_max_length < 1_000_000 else None
    embeddings = getattr(getattr(network.base_model, "embeddings", None), "position_embeddings", None)
    padding = cast(int | None, getattr(embeddings, "padding_idx", None))
    if padding is not None:
        # RoBERTa numbers positions from the one after the padding.
        positions -= padding + 1
    return min(positions, tokenizer.model_max_length)
