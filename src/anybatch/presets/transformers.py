"""Text classifiers and entity recognition with BERT-like models of transformers.

::

    anybatch serve transformers --weights distilbert/distilbert-base-uncased-finetuned-sst-2-english

The weights say what they were trained for, and with it which endpoint they
get: ``/v1/classify`` for a class of the whole text, ``/v1/ner`` for entities
in it.
"""

import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast, override

import numpy as np
import numpy.typing as npt
import torch
from pydantic import Field
from tokenizers import Tokenizer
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

from anybatch.model import Deferred, Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.classification import ClassifyParams, describe_classes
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

type Logits = npt.NDArray[np.float32]
# Label, score, start, and end of an entity.
type _Span = tuple[str, float, int, int]

# Texts under this many tokens share batches on a GPU with 16-bit floats. On an
# RTX 5060 Ti that gave 2% to 15% more texts per second than grouping by length
# alone. With 32-bit floats it gave up to 8% fewer, because padding costs more.
_SHORT_WITH_HALF = 32
# Label of the tokens that belong to no entity.
_OUTSIDE = "O"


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
    group : int
        Texts of one group may share a batch; see :func:`length_group`. The
        same for all if batches are packed.
    """

    fields: Mapping[str, list[int]]
    special: list[int]
    offsets: list[tuple[int, int]]
    group: int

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
    return text.group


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
    compile : bool
        Compile the network; see :mod:`anybatch.presets.compiling`.
    ahead : bool
        Start a batch without waiting for the one before.
    packing : bool
        Leave out the padding of batches, if the network can do it.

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
        self,
        network: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        device: torch.device,
        *,
        half: bool,
        compile: bool,
        ahead: bool,
        packing: bool,
    ) -> None:
        # Typed as a function that only takes the model itself, because of a decorator.
        module = cast(torch.nn.Module, network.eval())
        _ = module.to(device, torch.float16) if half else module.to(device)
        self.network: PreTrainedModel = network
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.lock: threading.Lock = threading.Lock()
        self.packed: PackedNetwork | None = None
        self._device: torch.device = device
        self._ahead: bool = ahead
        self._limit: int | None = _token_limit(network, tokenizer)
        self._shortest_group: int = _SHORT_WITH_HALF if half and device.type == "cuda" else 1
        self._names: list[str] = list(self._call_tokenizer("warm-up", truncate=False).fields)
        self._backend: Tokenizer | None = copy_backend(tokenizer, self._names)
        for sample in samples(tokenizer):
            if self._backend and self._encode(sample) != self._call_tokenizer(sample, truncate=False):
                self._backend = None
        self._compiled: CompiledNetwork | None = None
        if compile:
            self._compiled = CompiledNetwork(self._score, tokenizer, device, self._limit)
            self._compiled.warm_up(self.tokenize("warm-up", truncate=True).fields)
        if packing:
            sample = self.tokenize("warm-up", truncate=True).fields
            self.packed = PackedNetwork.create(network, tokenizer, device, sample=sample, compute=self._score)

    def is_quick(self, text: str) -> bool:
        """Tell whether a text is tokenized faster than another thread could start on it.

        Parameters
        ----------
        text : str
            The text.

        Returns
        -------
        bool
            Whether to call :meth:`tokenize` in the current thread.
        """
        return self._backend is not None and len(text) <= SHORT_CHARACTERS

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
        tokens = self._encode(text) if self._backend is not None else None
        if tokens is None or (truncate and self._limit is not None and len(tokens) > self._limit):
            tokens = self._call_tokenizer(text, truncate=truncate)
        check_length(len(tokens), self._limit)
        return tokens

    def _encode(self, text: str) -> _Tokens:
        """Split a text into tokens without the Python code around the tokenizer.

        Parameters
        ----------
        text : str
            The text.

        Returns
        -------
        _Tokens
            The same tokens as from :meth:`_call_tokenizer`, never cut.
        """
        assert self._backend is not None, "callers check it"
        encoding = self._backend.encode(text)
        fields = read_fields(encoding, self._names)
        return _Tokens(fields, encoding.special_tokens_mask, encoding.offsets, self._group(len(encoding)))

    def _call_tokenizer(self, text: str, *, truncate: bool) -> _Tokens:
        """Split a text into tokens the way the pipelines of transformers do.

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
        fields = cast(dict[str, list[int]], dict(encoded))
        special = fields.pop("special_tokens_mask")
        offsets = cast(list[tuple[int, int]], cast(object, fields.pop("offset_mapping")))
        return _Tokens(fields, special, offsets, self._group(len(special)))

    def _group(self, count: int) -> int:
        """Choose the group of a text.

        Parameters
        ----------
        count : int
            Its tokens.

        Returns
        -------
        int
            The group; see :class:`_Tokens`.
        """
        return length_group(count, self._shortest_group) if self.packed is None else 0

    def run(self, texts: Sequence[_Tokens]) -> torch.Tensor:
        """Run the network on a batch.

        Parameters
        ----------
        texts : Sequence[_Tokens]
            Texts, of any length if batches are packed.

        Returns
        -------
        torch.Tensor
            Logits as 32-bit floats, on the device; a GPU may still be
            computing them. Those of tokens are padded to the longest text or
            further.
        """
        fields = [text.fields for text in texts]
        with torch.inference_mode():
            logits = None
            if self._compiled is not None:
                max_tokens = None if self.packed is None else MAX_COMPILED_TOKENS
                logits = self._compiled.run(fields, ahead=self._ahead, max_tokens=max_tokens)
            # One text has no padding, and preparing a row takes time.
            if logits is None and self.packed is not None and len(texts) > 1:
                logits = self.packed.run(fields, self._score, ahead=self._ahead)
            if logits is None:
                logits = self._score(pad(self.tokenizer, fields, self._device, ahead=self._ahead))
            return logits.float()

    def _score(self, fields: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run the network.

        Parameters
        ----------
        fields : dict[str, torch.Tensor]
            What the tokenizer returned, ``(texts, tokens)`` each.

        Returns
        -------
        torch.Tensor
            Logits, a row for each text.
        """
        return self.network(**fields).logits


class TextClassifier(PreparesOnGpu, Model[str, TextClassifyParams]):
    """Classifies texts.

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
    """

    task = "classify"

    def __init__(self, weights: str, *, device: str, half: bool, compile: bool = False) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._half: bool = half
        self._compile: bool = compile

    @override
    def load(self) -> None:
        """Load the weights and classify two texts."""
        disable_progress_bar()
        network = AutoModelForSequenceClassification.from_pretrained(self._weights)
        self._encoder: _Encoder = _Encoder(
            network,
            _load_tokenizer(self._weights),
            self._device,
            half=self._half,
            compile=self._compile,
            ahead=self._ahead,
            packing=isinstance(self, PacksTexts),
        )
        config = network.config
        self._names: list[str] = [str(config.id2label[index]) for index in range(config.num_labels)]
        # The choice that the pipeline of transformers makes.
        self._activation: Literal["none", "sigmoid", "softmax"] = "softmax"
        if config.problem_type == "regression":
            self._activation = "none"
        elif config.problem_type == "multi_label_classification" or config.num_labels == 1:
            self._activation = "sigmoid"
        _ = self.forward.direct([self._encoder.tokenize(text, truncate=True) for text in ("warm-up", "a longer one")])

    @batched(max_batch_size=32, max_wait_ms=0, key=_batch_key)
    def forward(self, texts: list[_Tokens]) -> Iterable[Logits] | Deferred[Logits]:
        """Score the classes for a batch.

        Parameters
        ----------
        texts : list[_Tokens]
            Texts of similar length.

        Returns
        -------
        Iterable[Logits] | Deferred[Logits]
            Score of every class for each text: probabilities, unless the
            model was trained for regression.
        """
        return self._classify_batch(texts)

    def _classify_batch(self, texts: list[_Tokens]) -> Iterable[Logits] | Deferred[Logits]:
        """Do the work of :meth:`forward`, for a batch of any limits.

        Parameters
        ----------
        texts : list[_Tokens]
            The texts.

        Returns
        -------
        Iterable[Logits] | Deferred[Logits]
            As from :meth:`forward`.
        """

        def finish(logits: torch.Tensor) -> Iterable[Logits]:
            if self._activation == "softmax":
                logits = logits.softmax(-1)
            elif self._activation == "sigmoid":
                logits = logits.sigmoid()
            return logits.numpy()

        return finish_later((self._encoder.run(texts),), finish, ahead=self._ahead)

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
        if self._encoder.is_quick(item):
            tokens = self._encoder.tokenize(item, truncate=params.truncate)
        else:
            tokens = await self.offload(self._encoder.tokenize, item, truncate=params.truncate)
        self.count_tokens(len(tokens))
        return describe_classes(await self.forward(tokens), self._names, params)


class EntityRecognizer(PreparesOnGpu, Model[str, NerParams]):
    """Finds names, places, and other entities in texts.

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
    """

    task = "ner"

    def __init__(self, weights: str, *, device: str, half: bool, compile: bool = False) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._half: bool = half
        self._compile: bool = compile

    @override
    def load(self) -> None:
        """Load the weights and label two texts."""
        disable_progress_bar()
        network = AutoModelForTokenClassification.from_pretrained(self._weights)
        tokenizer = _load_tokenizer(self._weights)
        self._encoder: _Encoder = _Encoder(
            network,
            tokenizer,
            self._device,
            half=self._half,
            compile=self._compile,
            ahead=self._ahead,
            packing=isinstance(self, PacksTexts),
        )
        names = [str(network.config.id2label[index]) for index in range(network.config.num_labels)]
        # As the pipeline reads them: whether the label always starts an entity, what
        # neighbors must share to be joined, and the name in the response. Only "B-"
        # and "I-" are prefixes when joining, but "E-PER" is still called "PER".
        self._labels: list[tuple[bool, str, str]] = [
            (name.startswith("B-"), name.removeprefix("B-" if name.startswith("B-") else "I-"), name.split("-", 1)[-1])
            for name in names
        ]
        # Used only to join tokens into entities.
        self._pipeline: TokenClassificationPipeline = TokenClassificationPipeline(
            model=network, tokenizer=tokenizer, device=self._device
        )
        _ = self.forward.direct([self._encoder.tokenize(text, truncate=True) for text in ("warm-up", "a longer one")])

    @batched(max_batch_size=32, max_wait_ms=0, key=_batch_key)
    def forward(self, texts: list[_Tokens]) -> Iterable[Logits] | Deferred[Logits]:
        """Score the labels of every token in a batch.

        Parameters
        ----------
        texts : list[_Tokens]
            Texts of similar length.

        Returns
        -------
        Iterable[Logits] | Deferred[Logits]
            Logits by token and label for each text, without padding.
        """
        return self._label_batch(texts)

    def _label_batch(self, texts: list[_Tokens]) -> Iterable[Logits] | Deferred[Logits]:
        """Do the work of :meth:`forward`, for a batch of any limits.

        Parameters
        ----------
        texts : list[_Tokens]
            The texts.

        Returns
        -------
        Iterable[Logits] | Deferred[Logits]
            As from :meth:`forward`.
        """

        def finish(logits: torch.Tensor) -> Iterable[Logits]:
            pairs = zip(logits.numpy(), texts, strict=True)
            if self._encoder.tokenizer.padding_side == "left":
                return [scores[-len(text) :] for scores, text in pairs]
            return [scores[: len(text)] for scores, text in pairs]

        return finish_later((self._encoder.run(texts),), finish, ahead=self._ahead)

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
        if self._encoder.is_quick(item):
            tokens = self._encoder.tokenize(item, truncate=params.truncate)
        else:
            tokens = await self.offload(self._encoder.tokenize, item, truncate=params.truncate)
        self.count_tokens(len(tokens))
        logits = await self.forward(tokens)
        if params.aggregation == "simple" and self._encoder.is_quick(item):
            entities = self._join(item, tokens, logits, params.aggregation)
        else:
            entities = await self.offload(self._join, item, tokens, logits, params.aggregation)
        return {"entities": entities}

    def _join(self, text: str, tokens: _Tokens, logits: Logits, aggregation: str) -> list[dict[str, object]]:
        """Join labelled tokens into entities.

        Parameters
        ----------
        text : str
            The text.
        tokens : _Tokens
            Its tokens.
        logits : Logits
            Scores by token and label.
        aggregation : str
            Strategy of transformers.

        Returns
        -------
        list[dict[str, object]]
            Label, score, text, and position of each entity.
        """
        spans = (
            self._join_neighbors(tokens, logits)
            if aggregation == "simple"
            else self._join_words(text, tokens, logits, aggregation)
        )
        entities: list[dict[str, object]] = []
        for label, score, start, end in spans:
            # Some tokenizers count the space before a word as part of it.
            start += len(text[start:end]) - len(text[start:end].lstrip())
            entities.append(
                {"label": label, "score": round(score, 4), "text": text[start:end], "start": start, "end": end}
            )
        return entities

    def _join_neighbors(self, tokens: _Tokens, logits: Logits) -> list[_Span]:
        """Join neighbors with the same label: the strategy ``simple``.

        The pipeline of transformers does the same several times slower,
        because it describes every token in a dict first.

        Parameters
        ----------
        tokens : _Tokens
            Tokens of the text.
        logits : Logits
            Scores by token and label.

        Returns
        -------
        list[_Span]
            The entities in the order of the text.
        """
        exponents = np.exp(logits - logits.max(-1, keepdims=True))
        scores = exponents.max(-1) / exponents.sum(-1)
        spans: list[_Span] = []
        members: list[int] = []
        labels = cast(list[int], logits.argmax(-1).tolist())

        def finish() -> None:
            if members and (name := self._labels[labels[members[0]]][2]) != _OUTSIDE:
                start, end = tokens.offsets[members[0]][0], tokens.offsets[members[-1]][1]
                spans.append((name, float(scores[members].mean()), start, end))

        for index, label in enumerate(labels):
            if tokens.special[index]:
                continue
            is_first, kind, _ = self._labels[label]
            if members and kind == self._labels[labels[members[-1]]][1] and not is_first:
                members.append(index)
                continue
            finish()
            members = [index]
        finish()
        return spans

    def _join_words(self, text: str, tokens: _Tokens, logits: Logits, aggregation: str) -> list[_Span]:
        """Join tokens with the pipeline of transformers.

        Parameters
        ----------
        text : str
            The text.
        tokens : _Tokens
            Its tokens.
        logits : Logits
            Scores by token and label.
        aggregation : str
            Strategy of transformers.

        Returns
        -------
        list[_Span]
            The entities in the order of the text.
        """
        outputs = {
            "logits": torch.from_numpy(logits)[None],
            "input_ids": torch.tensor([tokens.fields["input_ids"]]),
            "special_tokens_mask": torch.tensor([tokens.special]),
            "offset_mapping": [tokens.offsets],
            "sentence": text,
        }
        with self._encoder.lock:
            found = self._pipeline.postprocess([outputs], aggregation_strategy=AggregationStrategy(aggregation))
        return [
            (
                cast(str, entity["entity_group"]),
                float(cast(float, entity["score"])),
                cast(int, entity["start"]),
                cast(int, entity["end"]),
            )
            for entity in cast(list[dict[str, object]], found)
        ]


class PackedTextClassifier(PacksTexts, TextClassifier):
    """Classifies batches without padding; see :mod:`anybatch.presets.packing`.

    A class of its own because the limits of a batch belong to the class. If
    the network turns out not to support it, batches are padded.
    """

    @override
    def load(self) -> None:
        """Load the weights, and try a batch without padding."""
        super().load()
        self._packed = self._encoder.packed

    @batched(max_batch_size=MAX_PACKED_TEXTS, max_wait_ms=0, key=_batch_key)
    @override
    def forward(self, texts: list[_Tokens]) -> Iterable[Logits] | Deferred[Logits]:
        """Score the classes for a batch.

        Parameters
        ----------
        texts : list[_Tokens]
            Texts of any length.

        Returns
        -------
        Iterable[Logits] | Deferred[Logits]
            As from :class:`TextClassifier`.
        """
        return self._classify_batch(texts)


class PackedEntityRecognizer(PacksTexts, EntityRecognizer):
    """Labels batches without padding; see :class:`PackedTextClassifier`."""

    @override
    def load(self) -> None:
        """Load the weights, and try a batch without padding."""
        super().load()
        self._packed = self._encoder.packed

    @batched(max_batch_size=MAX_PACKED_TEXTS, max_wait_ms=0, key=_batch_key)
    @override
    def forward(self, texts: list[_Tokens]) -> Iterable[Logits] | Deferred[Logits]:
        """Score the labels of every token in a batch.

        Parameters
        ----------
        texts : list[_Tokens]
            Texts of any length.

        Returns
        -------
        Iterable[Logits] | Deferred[Logits]
            As from :class:`EntityRecognizer`.
        """
        return self._label_batch(texts)


def create(
    weights: str, *, device: str = "auto", half: bool = False, compile: bool = False, packing: bool = True
) -> TextClassifier | EntityRecognizer:
    """Create the preset.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, or a folder.
    device : str
        PyTorch device; ``"auto"`` takes a GPU if there is one.
    half : bool
        Use 16-bit floats.
    compile : bool
        Compile the network; see :mod:`anybatch.presets.compiling`.
    packing : bool
        Leave out the padding of batches where possible, on an NVIDIA GPU with
        `half`; see :mod:`anybatch.presets.packing`.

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
    is_packed = packing and can_pack(resolve_device(device), half=half)
    architecture = next(iter(config.architectures or ()), "unknown")
    if architecture.endswith("ForSequenceClassification"):
        classifier = PackedTextClassifier if is_packed else TextClassifier
        return classifier(weights, device=device, half=half, compile=compile)
    if architecture.endswith("ForTokenClassification"):
        recognizer = PackedEntityRecognizer if is_packed else EntityRecognizer
        return recognizer(weights, device=device, half=half, compile=compile)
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
