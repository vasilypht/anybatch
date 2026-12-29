"""Request parameters of the ready-made models, for type checkers and editors.

The server checks the values and owns the defaults, so nothing is repeated
here: a parameter that is left out, or is ``None``, is not sent.
"""

from collections.abc import Sequence
from typing import Literal, TypedDict


class DetectParams(TypedDict, total=False):
    """Parameters of ``detect``.

    Attributes
    ----------
    conf : float | None
        Lowest score to return, from 0 to 1.
    iou : float | None
        Boxes of one class that overlap more than this are merged.
    max_det : int | None
        Most detections per image.
    classes : Sequence[int] | None
        Return only these class ids.
    """

    conf: float | None
    iou: float | None
    max_det: int | None
    classes: Sequence[int] | None


class SegmentParams(DetectParams, total=False):
    """Parameters of ``segment``: those of ``detect`` and the mask format.

    Attributes
    ----------
    mask_format : Literal["polygon", "rle"] | None
        Approximate outlines, or exact COCO run-length encoding.
    """

    mask_format: Literal["polygon", "rle"] | None


class OcrParams(TypedDict, total=False):
    """Parameters of ``ocr``; which of them exist depends on the preset.

    Attributes
    ----------
    min_score : float | None
        Leave out lines recognized with a lower score.
    text_threshold : float | None
        Lowest confidence that a region is text.
    low_text : float | None
        Lower bound for the edges of a text region.
    link_threshold : float | None
        Lowest confidence that neighboring characters belong together.
    box_thresh : float | None
        Lowest confidence that a region is text, for ``paddleocr``.
    unclip_ratio : float | None
        How far to extend the regions of text, for ``paddleocr``.
    """

    min_score: float | None
    text_threshold: float | None
    low_text: float | None
    link_threshold: float | None
    box_thresh: float | None
    unclip_ratio: float | None


class TranscribeParams(TypedDict, total=False):
    """Parameters of ``transcribe``.

    Attributes
    ----------
    word_timestamps : bool | None
        Add the start and the end of every word.
    """

    word_timestamps: bool | None


class ClassifyParams(TypedDict, total=False):
    """Parameters of ``classify``.

    Attributes
    ----------
    top_k : int | None
        Number of best classes in ``top``.
    truncate : bool | None
        Cut texts over the limit of the model instead of refusing them, for
        ``transformers``.
    """

    top_k: int | None
    truncate: bool | None


class EmbeddingsParams(TypedDict, total=False):
    """Parameters of ``embeddings``.

    Attributes
    ----------
    dimensions : int | None
        Return only this many first numbers, scaled to length 1.
    prompt : str | None
        Text to put before each input, such as an instruction. An empty string
        turns off the default prompt of the model.
    prompt_name : str | None
        Prompt that the server knows by this name, such as ``query``. Not
        together with ``prompt``.
    truncate : bool | None
        Cut texts over the limit of the model instead of refusing them.
    """

    dimensions: int | None
    prompt: str | None
    prompt_name: str | None
    truncate: bool | None


class NerParams(TypedDict, total=False):
    """Parameters of ``ner``.

    Attributes
    ----------
    aggregation : Literal["simple", "first", "average", "max"] | None
        How to join tokens into entities; ``simple`` may split a word.
    truncate : bool | None
        Cut texts over the limit of the model instead of refusing them.
    """

    aggregation: Literal["simple", "first", "average", "max"] | None
    truncate: bool | None


class RerankParams(TypedDict, total=False):
    """Parameters of ``rerank``.

    Attributes
    ----------
    top_n : int | None
        Return only this many best documents.
    return_documents : bool | None
        Repeat the text of each document in the results.
    prompt : str | None
        Instruction for the model, in place of its own.
    prompt_name : str | None
        Prompt of the model to use, by name.
    truncate : bool | None
        Cut documents over the limit of the model instead of refusing them.
    """

    top_n: int | None
    return_documents: bool | None
    prompt: str | None
    prompt_name: str | None
    truncate: bool | None
