"""Rerankers: cross-encoders of sentence-transformers, which score documents for a query.

::

    anybatch serve rerank --weights BAAI/bge-reranker-v2-m3

Each document is read together with the query, so a request with 50 documents
is 50 items for the network, and they share batches with other requests. Both
kinds of rerankers work: classifiers with one output, such as BGE, and language
models that answer "yes" or "no", such as Qwen3-Reranker.
"""

import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, cast, override

import torch
from pydantic import BaseModel, ConfigDict, Field
from sentence_transformers import CrossEncoder
from sentence_transformers.base.modules import Transformer
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerBase
from transformers.utils.logging import disable_progress_bar

from anybatch.errors import InvalidInputError
from anybatch.model import Deferred, Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.compiling import CompiledNetwork
from anybatch.presets.devices import PreparesOnGpu, finish_later, resolve_device
from anybatch.presets.packing import MAX_COMPILED_TOKENS, MAX_PACKED_TEXTS, PackedNetwork, PacksTexts, can_pack
from anybatch.presets.texts import copy_backend, length_group, pad, read_fields, samples


class RerankInput(BaseModel):
    """A query and the documents to order by relevance to it.

    Attributes
    ----------
    query : str
        What is searched for.
    documents : list[str]
        Texts to score; at least one.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    query: str
    documents: list[str] = Field(min_length=1)


class RerankParams(Params):
    """Request parameters.

    Attributes
    ----------
    top_n : int | None
        Return only this many best documents; all of them by default.
    return_documents : bool
        Repeat the text of each document in the results.
    prompt : str | None
        Instruction for the model, in place of its own. Models without a chat
        template get it in front of the query.
    prompt_name : str | None
        Prompt of the model to use, by name.
    truncate : bool
        Cut a pair over the limit of the model. Without it such a pair is an
        error.
    """

    top_n: int | None = Field(None, ge=1, description="Return only this many best documents.")
    return_documents: bool = False
    prompt: str | None = Field(None, description="Instruction for the model, in place of its own.")
    prompt_name: str | None = None
    truncate: bool = False


@dataclass(frozen=True, slots=True)
class _Pair:
    """The query and one document, ready for the network.

    Attributes
    ----------
    fields : Mapping[str, list[int]]
        ``input_ids``, ``attention_mask``, and whatever else the tokenizer
        returns for each token.
    group : int
        Pairs of one group may share a batch; see :func:`length_group`. The
        same for all if batches are packed.
    """

    fields: Mapping[str, list[int]]
    group: int

    def __len__(self) -> int:
        """Count the tokens.

        Returns
        -------
        int
            Their number, special ones included.
        """
        return len(self.fields["input_ids"])


def _batch_key(pair: _Pair) -> int:
    """Group pairs of similar length.

    Parameters
    ----------
    pair : _Pair
        Item of a batch.

    Returns
    -------
    int
        Group of its length.
    """
    return pair.group


class Reranker(PreparesOnGpu, Model[RerankInput, RerankParams]):
    """Orders documents by relevance to a query.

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

    task = "rerank"

    def __init__(self, weights: str, *, device: str, half: bool, compile: bool = False) -> None:
        self._weights: str = weights
        self._device: torch.device = resolve_device(device)
        self._half: bool = half
        self._compile: bool = compile
        # Tokenizers keep the truncation setting inside, so two threads must
        # not use one with different settings.
        self._lock: threading.Lock = threading.Lock()
        self._packed: PackedNetwork | None = None

    @override
    def load(self) -> None:
        """Load the weights and score two documents.

        Raises
        ------
        PresetError
            If the model is not a reranker for texts.
        """
        disable_progress_bar()
        network = CrossEncoder(self._weights, device=str(self._device))
        if network.num_labels != 1:
            raise PresetError(
                f"{self._weights} gives {network.num_labels} scores for a pair of texts, but a reranker gives one."
            )
        self._network: CrossEncoder = network.half() if self._half else network
        _ = self._network.eval()
        self._activation: Callable[[torch.Tensor], torch.Tensor] = network.activation_fn or torch.nn.Identity()
        self._limit: int | None = network.max_seq_length
        self._prompts: Mapping[str, str | None] = network.prompts
        self._default_prompt: str | None = self._prompts.get(network.default_prompt_name or "")
        self._tokenizer: PreTrainedTokenizerBase = cast(PreTrainedTokenizerBase, network.tokenizer)
        features = network.preprocess([("warm-up", "warm-up")])
        if not {"input_ids", "attention_mask"} <= features.keys():
            raise PresetError(f"{self._weights} is not a transformer for text, so it cannot be served as a reranker.")
        # Besides the tokens the network takes settings that are the same for every
        # pair. For language models "logits_to_keep" is one: without it they score
        # every token for every word they know, gigabytes for a batch of long pairs.
        self._settings: dict[str, object] = {
            name: value for name, value in features.items() if not isinstance(value, torch.Tensor)
        }
        self._names: tuple[str, ...] = tuple(name for name in features if name not in self._settings)
        self._backend: Tokenizer | None = self._copy_backend()
        self._compiled: CompiledNetwork | None = None
        warm_up = RerankInput(query="warm-up", documents=["short", "a longer one"])
        pairs = self._tokenize(warm_up, self._default_prompt, truncate=True)
        _ = self.forward.direct(pairs)
        if self._compile:
            self._compiled = CompiledNetwork(self._score, self._tokenizer, self._device, self._limit)
            self._compiled.warm_up(pairs[0].fields)

    @batched(max_batch_size=32, max_wait_ms=0, key=_batch_key)
    def forward(self, pairs: list[_Pair]) -> Iterable[float] | Deferred[float]:
        """Score a batch.

        Parameters
        ----------
        pairs : list[_Pair]
            Pairs of similar length.

        Returns
        -------
        Iterable[float] | Deferred[float]
            One score for each pair, higher for a more relevant document.
        """
        return self._score_batch(pairs)

    def _score_batch(self, pairs: list[_Pair]) -> Iterable[float] | Deferred[float]:
        """Score a batch in the way that is fastest for it.

        Parameters
        ----------
        pairs : list[_Pair]
            As in :meth:`forward`; of any length if batches are packed.

        Returns
        -------
        Iterable[float] | Deferred[float]
            One score for each pair.
        """
        fields = [pair.fields for pair in pairs]
        with torch.inference_mode():
            scores = None
            if self._compiled is not None:
                max_tokens = None if self._packed is None else MAX_COMPILED_TOKENS
                scores = self._compiled.run(fields, ahead=self._ahead, max_tokens=max_tokens)
            # One pair has no padding, and preparing a row takes time.
            if scores is None and self._packed is not None and len(pairs) > 1:
                scores = self._packed.run(fields, self._score, ahead=self._ahead)
            if scores is None:
                scores = self._score(pad(self._tokenizer, fields, self._device, ahead=self._ahead))
            # In 16 bits the sigmoid would make close scores equal.
            return finish_later((self._activation(scores.float()).reshape(-1),), torch.Tensor.tolist, ahead=self._ahead)

    def _score(self, fields: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run the network.

        Parameters
        ----------
        fields : dict[str, torch.Tensor]
            What the tokenizer returned, ``(pairs, tokens)`` each.

        Returns
        -------
        torch.Tensor
            Scores before the activation, a row for each pair.
        """
        return self._network({**fields, **self._settings})["scores"]

    @override
    async def run(self, item: RerankInput, params: RerankParams) -> dict[str, object]:
        """Order the documents of one query.

        Parameters
        ----------
        item : RerankInput
            The query and its documents.
        params : RerankParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            ``results``, the best document first. ``index`` is the position of
            the document in the request.

        Raises
        ------
        InvalidInputError
            If a document is too long together with the query, or the model has
            no such prompt.
        """
        if params.prompt is not None and params.prompt_name is not None:
            raise InvalidInputError("Pass prompt or prompt_name, not both.")
        if params.prompt_name is not None and params.prompt_name not in self._prompts:
            known = ", ".join(self._prompts) or "none"
            raise InvalidInputError(f"prompt_name: the model has no prompt {params.prompt_name!r}. Known: {known}.")
        prompt = params.prompt
        if prompt is None:
            prompt = self._prompts[params.prompt_name] if params.prompt_name is not None else self._default_prompt
        pairs = await self.offload(self._tokenize, item, prompt, truncate=params.truncate)
        self.count_tokens(sum(map(len, pairs)))
        scores = await self.forward.map(pairs)
        order = sorted(range(len(scores)), key=lambda index: -scores[index])[: params.top_n]
        results: list[dict[str, object]] = [{"index": index, "relevance_score": scores[index]} for index in order]
        if params.return_documents:
            for result, index in zip(results, order, strict=True):
                result["document"] = {"text": item.documents[index]}
        return {"results": results}

    def _tokenize(self, item: RerankInput, prompt: str | None, *, truncate: bool) -> list[_Pair]:
        """Split the pairs of one request into tokens, as ``CrossEncoder.predict`` does.

        Parameters
        ----------
        item : RerankInput
            The query and its documents.
        prompt : str | None
            Instruction for the model.
        truncate : bool
            Cut pairs over the limit.

        Returns
        -------
        list[_Pair]
            One pair for each document, in order.

        Raises
        ------
        InvalidInputError
            If a pair is over the limit; says which one.
        """
        query = item.query
        if prompt and self._settings["modality"] == "text":
            # What the library does too. But it also keeps the length of every
            # prompt it has seen, and here prompts come from clients.
            query, prompt = prompt + query, None
        pairs = None if self._backend is None else self._encode(query, item.documents)
        # Without a limit of its own, the model may still have one in its tokenizer.
        if pairs is None or (truncate and (self._limit is None or max(map(len, pairs)) > self._limit)):
            pairs = self._preprocess(query, item.documents, prompt, truncate=truncate)
        self._check_lengths(pairs)
        return pairs

    def _preprocess(
        self, query: str, documents: Sequence[str], prompt: str | None = None, *, truncate: bool = False
    ) -> list[_Pair]:
        """Split pairs into tokens with the code of the library.

        Parameters
        ----------
        query : str
            The query.
        documents : Sequence[str]
            The documents.
        prompt : str | None
            Instruction for a model with a chat template.
        truncate : bool
            Cut pairs over the limit.

        Returns
        -------
        list[_Pair]
            One pair for each document, in order.
        """
        # "verbose" is off because the tokenizer warns about texts over the limit.
        settings = {"text": {"truncation": "longest_first" if truncate else False, "verbose": False}}
        with self._lock:
            features = self._network.preprocess(
                [(query, document) for document in documents], prompt=prompt, processing_kwargs=settings
            )
        kept = cast(torch.Tensor, features["attention_mask"]).bool()
        columns = {name: value for name, value in features.items() if isinstance(value, torch.Tensor)}
        # The padding is dropped: a batch mixes documents of several requests.
        return [
            self._pair({name: cast(list[int], value[row][mask].tolist()) for name, value in columns.items()})
            for row, mask in enumerate(kept)
        ]

    def _encode(self, query: str, documents: Sequence[str]) -> list[_Pair]:
        """Split pairs into tokens without the Python code around the tokenizer.

        For 20 short documents it takes a third of the time, and most of that
        without the GIL.

        Parameters
        ----------
        query : str
            The query.
        documents : Sequence[str]
            The documents.

        Returns
        -------
        list[_Pair]
            The same pairs as from :meth:`_preprocess`, never cut.
        """
        assert self._backend is not None, "callers check it"
        encodings = self._backend.encode_batch([(query, document) for document in documents])
        return [self._pair(read_fields(encoding, self._names)) for encoding in encodings]

    def _pair(self, fields: Mapping[str, list[int]]) -> _Pair:
        """Put a pair into its group.

        Parameters
        ----------
        fields : Mapping[str, list[int]]
            What the tokenizer returned.

        Returns
        -------
        _Pair
            The pair.
        """
        return _Pair(fields, length_group(len(fields["input_ids"])) if self._packed is None else 0)

    def _copy_backend(self) -> Tokenizer | None:
        """Copy the tokenizer written in Rust, if it alone gives the right tokens.

        Returns
        -------
        Tokenizer | None
            The copy, or ``None`` if the model needs the code around it, as
            those with a chat template do.
        """
        self._backend = copy_backend(self._tokenizer, self._names) if self._settings["modality"] == "text" else None
        texts = samples(self._tokenizer)
        if self._backend is None or any(self._encode(text, texts) != self._preprocess(text, texts) for text in texts):
            return None
        return self._backend

    def _check_lengths(self, pairs: Sequence[_Pair]) -> None:
        """Refuse a document that the model cannot read in full.

        Parameters
        ----------
        pairs : Sequence[_Pair]
            Pairs of one request.

        Raises
        ------
        InvalidInputError
            If a pair is over the limit.
        """
        for index, pair in enumerate(pairs):
            if self._limit is not None and len(pair) > self._limit:
                raise InvalidInputError(
                    f"documents[{index}] has {len(pair)} tokens together with the query, but the model reads at most "
                    + f"{self._limit}. Split it, or pass truncate=true to drop the end."
                )


class PackedReranker(PacksTexts, Reranker):
    """Scores batches without padding; see :mod:`anybatch.presets.packing`.

    A class of its own because the limits of a batch belong to the class. If
    the network turns out not to support it, batches are padded.
    """

    @override
    def load(self) -> None:
        """Load the weights, and try a batch without padding."""
        super().load()
        warm_up = RerankInput(query="warm-up", documents=["short"])
        (pair,) = self._tokenize(warm_up, self._default_prompt, truncate=True)
        network = cast(Transformer, self._network[0]).auto_model
        self._packed = PackedNetwork.create(
            network, self._tokenizer, self._device, sample=pair.fields, compute=self._score
        )

    @batched(max_batch_size=MAX_PACKED_TEXTS, max_wait_ms=0, key=_batch_key)
    @override
    def forward(self, pairs: list[_Pair]) -> Iterable[float] | Deferred[float]:
        """Score a batch.

        Parameters
        ----------
        pairs : list[_Pair]
            Pairs of any length.

        Returns
        -------
        Iterable[float] | Deferred[float]
            One score for each pair, higher for a more relevant document.
        """
        return self._score_batch(pairs)


def create(
    weights: str, *, device: str = "auto", half: bool = False, compile: bool = False, packing: bool = True
) -> Reranker:
    """Create the preset.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, such as ``BAAI/bge-reranker-v2-m3``, or a folder.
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
    Reranker
        Model, not loaded.
    """
    preset = PackedReranker if packing and can_pack(resolve_device(device), half=half) else Reranker
    return preset(weights, device=device, half=half, compile=compile)
