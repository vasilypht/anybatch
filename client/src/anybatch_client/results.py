"""What the methods of the client return.

Fields that a newer server adds are kept and readable as attributes, so an
older client does not break on them.
"""

import base64
import sys
from array import array
from collections.abc import Mapping, Sequence
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, PrivateAttr, ValidationError, field_validator

from anybatch_client.errors import InvalidResponseError

type Point = tuple[float, float]
type Box = tuple[float, float, float, float]


class Record(BaseModel):
    """Read-only data that tolerates unknown fields."""

    model_config = ConfigDict(extra="allow", frozen=True)


class Usage(Record):
    """What a request consumed.

    Attributes
    ----------
    inputs : int
        Number of images, texts, or rows.
    prompt_tokens : int | None
        Tokens the model read; ``None`` if it does not work with tokens.
    total_tokens : int | None
        The same number, under the second name OpenAI's API has for it.
    """

    inputs: int
    prompt_tokens: int | None = None
    total_tokens: int | None = None


class Timings(Record):
    """Where the server spent the time of a request, in milliseconds.

    Attributes
    ----------
    decode_ms : float
        Decoding of images.
    queue_ms : float
        Waiting for the model, summed over stages.
    infer_ms : float
        Running the model, summed over stages.
    remote_ms : dict[str, float]
        Waiting for models on other servers, by name in the model that calls
        them; empty if it calls none.
    total_ms : float
        From the arrival of the request to its answer.
    """

    decode_ms: float
    queue_ms: float
    infer_ms: float
    remote_ms: dict[str, float] = {}
    total_ms: float


class ResponseInfo(Record):
    """Facts about the whole request, shared by all of its results.

    Attributes
    ----------
    id : str
        Request id, which also appears in the server's log.
    model : str
        Name of the model that answered.
    created : int
        Unix time of the answer, in seconds.
    usage : Usage
        What the request consumed.
    timings : Timings
        Where the time went.
    """

    id: str
    model: str
    created: int
    usage: Usage
    timings: Timings


class Result(Record):
    """Result for one input; the base of all others.

    ``infer`` returns it as is. Subclass it with the fields of your own model
    and pass the class as ``result_type`` to have them checked and typed.
    """

    _response: ResponseInfo | None = PrivateAttr(default=None)

    @property
    def response(self) -> ResponseInfo:
        """Request id, usage, and timings.

        Returns
        -------
        ResponseInfo
            The same object for all inputs of one request.

        Raises
        ------
        RuntimeError
            If the result belongs to a background job or was not received
            from a server.
        """
        if self._response is None:
            raise RuntimeError("Results of background jobs, or created by hand, have no response details.")
        return self._response


class Detection(Record):
    """An object found in an image.

    Attributes
    ----------
    label : str
        Name of the class.
    label_id : int
        Number of the class.
    score : float
        Confidence, from 0 to 1.
    box : Box
        ``x1, y1, x2, y2`` in pixels of the original image.
    """

    label: str
    label_id: int
    score: float
    box: Box


class DetectResult(Result):
    """Objects found in one image.

    Attributes
    ----------
    width : int
        Width of the image in pixels.
    height : int
        Height of the image in pixels.
    detections : list[Detection]
        The objects; empty if there are none.
    """

    width: int
    height: int
    detections: list[Detection]


class PolygonMask(Record):
    """An approximate mask.

    Attributes
    ----------
    format : Literal["polygon"]
        Tells the mask formats apart.
    points : list[list[Point]]
        One outline for each visible part of the object, in pixels.
    """

    format: Literal["polygon"]
    points: list[list[Point]]


class RleMask(Record):
    """An exact mask in COCO's uncompressed run-length encoding.

    Attributes
    ----------
    format : Literal["rle"]
        Tells the mask formats apart.
    size : tuple[int, int]
        Height and width of the image.
    counts : list[int]
        Lengths of alternating runs of background and object, column by
        column, starting with background.
    """

    format: Literal["rle"]
    size: tuple[int, int]
    counts: list[int]


class Segment(Detection):
    """An object with its mask.

    Attributes
    ----------
    mask : PolygonMask | RleMask
        In the format chosen with ``mask_format``.
    """

    mask: Annotated[PolygonMask | RleMask, Field(discriminator="format")]


class SegmentResult(Result):
    """Objects and their masks in one image.

    Attributes
    ----------
    width : int
        Width of the image in pixels.
    height : int
        Height of the image in pixels.
    detections : list[Segment]
        The objects; empty if there are none.
    """

    width: int
    height: int
    detections: list[Segment]


class OcrLine(Record):
    """A recognized line of text.

    Attributes
    ----------
    text : str
        The text.
    score : float
        Confidence, from 0 to 1.
    polygon : list[Point]
        Four corners in pixels; the line may be slanted.
    """

    text: str
    score: float
    polygon: list[Point]


class OcrResult(Result):
    r"""Text of one image.

    Attributes
    ----------
    text : str
        All lines, separated by ``\n``.
    lines : list[OcrLine]
        The lines from top to bottom.
    """

    text: str
    lines: list[OcrLine]


class SpeechWord(Record):
    """A word with its place in a recording.

    Attributes
    ----------
    word : str
        The word, with the punctuation after it.
    start : float
        Start in seconds from the start of the recording.
    end : float
        End in seconds.
    """

    word: str
    start: float
    end: float


class SpeechSegment(Record):
    """Speech between two pauses.

    Attributes
    ----------
    start : float
        Start in seconds from the start of the recording.
    end : float
        End in seconds.
    text : str
        What was said.
    words : list[SpeechWord] | None
        Its words, if ``word_timestamps`` asked for them.
    """

    start: float
    end: float
    text: str
    words: list[SpeechWord] | None = None


class TranscribeResult(Result):
    """Speech of one recording.

    Attributes
    ----------
    text : str
        The whole text; empty if nobody speaks.
    duration : float
        Length of the recording in seconds.
    segments : list[SpeechSegment]
        The same text in parts, in the order of time.
    """

    text: str
    duration: float
    segments: list[SpeechSegment]


class ClassScore(Record):
    """A class and its probability.

    Attributes
    ----------
    label : str
        Name of the class.
    label_id : int
        Number of the class.
    score : float | None
        Probability, or ``None`` if the model does not give any.
    """

    label: str
    label_id: int
    score: float | None


class ClassifyResult(Result):
    """Class of one input.

    Attributes
    ----------
    label : str
        Name of the best class.
    label_id : int
        Number of the best class.
    score : float | None
        Its probability, or ``None`` if the model does not give any.
    top : list[ClassScore]
        Best classes, the best one included, in descending order.
    """

    label: str
    label_id: int
    score: float | None
    top: list[ClassScore]


class EmbeddingsResult(Result):
    """Vector of one text.

    Attributes
    ----------
    embedding : list[float]
        The vector.
    """

    embedding: list[float]

    @field_validator("embedding", mode="before")
    @classmethod
    def _decode(cls, value: object) -> object:
        """Read a vector sent as base64 of little-endian 32-bit floats.

        Parameters
        ----------
        value : object
            What the server sent.

        Returns
        -------
        object
            The numbers; a value that is not a string is returned as it is.

        Raises
        ------
        ValueError
            If the string is not such a vector.
        """
        if not isinstance(value, str):
            return value
        vector = array("f")
        vector.frombytes(base64.b64decode(value, validate=True))
        if sys.byteorder == "big":
            vector.byteswap()
        return vector.tolist()


class Entity(Record):
    """A name, a place, or another entity in a text.

    Attributes
    ----------
    label : str
        Kind of the entity, as the model names it.
    score : float
        Confidence, from 0 to 1.
    text : str
        The entity as it is written in the text.
    start : int
        Position of its first character.
    end : int
        Position after its last character: ``text == source[start:end]``.
    """

    label: str
    score: float
    text: str
    start: int
    end: int


class NerResult(Result):
    """Entities of one text.

    Attributes
    ----------
    entities : list[Entity]
        The entities in the order of the text; empty if there are none.
    """

    entities: list[Entity]


class RankedText(Record):
    """Text of a document in the results of a reranker.

    Attributes
    ----------
    text : str
        The document as it was sent.
    """

    text: str


class RankedDocument(Record):
    """A document with its relevance to the query.

    Attributes
    ----------
    index : int
        Position of the document in the request.
    relevance_score : float
        Higher for a more relevant document. The scale depends on the model:
        many give 0 to 1, some an unbounded number.
    document : RankedText | None
        The text, if ``return_documents`` asked for it.
    """

    index: int
    relevance_score: float
    document: RankedText | None = None


class RerankResult(Result):
    """Documents ordered by relevance to one query.

    Attributes
    ----------
    results : list[RankedDocument]
        The best document first; at most ``top_n``.
    """

    results: list[RankedDocument]


class PredictResult(Result):
    """Prediction for one input.

    Attributes
    ----------
    output : JsonValue
        A number for a regressor, a list if it has several targets.
    """

    output: JsonValue


class ModelInfo(Record):
    """A model the server runs.

    Attributes
    ----------
    id : str
        Name of the model.
    task : str
        Its task, such as ``detect``: the method to call.
    """

    id: str
    task: str


class _InferenceBody(ResponseInfo):
    """Body of a successful inference response.

    Attributes
    ----------
    data : list[dict[str, JsonValue]]
        One entry for each input, in order.
    """

    data: list[dict[str, JsonValue]]


class _ModelsBody(Record):
    """Body of the list of models.

    Attributes
    ----------
    data : list[ModelInfo]
        The models.
    """

    data: list[ModelInfo]


def parse_results[ResultT: Result](
    content: bytes, task: str, expected: int, result_type: type[ResultT]
) -> list[ResultT]:
    """Read a successful inference response.

    Parameters
    ----------
    content : bytes
        Body of the response.
    task : str
        Task that was called, for the error message.
    expected : int
        Number of inputs sent.
    result_type : type[ResultT]
        Class of each result.

    Returns
    -------
    list[ResultT]
        One result for each input, in order.

    Raises
    ------
    InvalidResponseError
        If the body has another shape or another number of results.
    """
    try:
        body = _InferenceBody.model_validate_json(content)
    except ValidationError as exc:
        raise InvalidResponseError("The answer is not that of an anybatch server.") from exc
    if len(body.data) != expected:
        raise InvalidResponseError(f"The server returned {len(body.data)} results for {expected} inputs.")
    info = ResponseInfo(id=body.id, model=body.model, created=body.created, usage=body.usage, timings=body.timings)
    results: list[ResultT] = []
    for entry in body.data:
        result = parse_entry(entry, task, body.model, result_type)
        # Set only here, so callers cannot replace it.
        result._response = info  # pyright: ignore[reportPrivateUsage]
        results.append(result)
    return results


def parse_entry[ResultT: Result](
    entry: Mapping[str, JsonValue], task: str, model: str, result_type: type[ResultT]
) -> ResultT:
    """Read the result for one input.

    Parameters
    ----------
    entry : Mapping[str, JsonValue]
        Element of ``data``.
    task : str
        Task that was called, for the error message.
    model : str
        Name of the model, for the error message.
    result_type : type[ResultT]
        Class of the result.

    Returns
    -------
    ResultT
        The result.

    Raises
    ------
    InvalidResponseError
        If the entry does not fit the class.
    """
    # Position and type of the entry: the caller knows both.
    fields = {name: value for name, value in entry.items() if name not in ("index", "object")}
    try:
        return result_type.model_validate(fields)
    except ValidationError as exc:
        raise InvalidResponseError(
            f"The model {model!r} does not answer {task!r} with a {result_type.__name__}"
            + f" (see {_locations(exc)}); for a model of your own, call infer({task!r}, ...)."
        ) from exc


def parse_models(content: bytes) -> list[ModelInfo]:
    """Read the list of models.

    Parameters
    ----------
    content : bytes
        Body of the response.

    Returns
    -------
    list[ModelInfo]
        The models.

    Raises
    ------
    InvalidResponseError
        If the body has another shape.
    """
    try:
        return _ModelsBody.model_validate_json(content).data
    except ValidationError as exc:
        raise InvalidResponseError("The answer is not that of an anybatch server.") from exc


def _locations(exc: ValidationError) -> str:
    """Name the fields that did not fit, without their values.

    Values may hold recognized text, which must not end up in logs.

    Parameters
    ----------
    exc : ValidationError
        What pydantic reported.

    Returns
    -------
    str
        Up to three paths, such as ``detections.0.box``.
    """
    places: Sequence[str] = [".".join(map(str, error["loc"])) for error in exc.errors(include_input=False)]
    return ", ".join(places[:3])
