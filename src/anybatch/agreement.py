"""Tell whether two answers of the HTTP API say the same.

Options such as ``--half`` move scores and boxes a little in almost every
answer, so equal JSON would be too much to ask. Two answers are the same if a
client would act on them in the same way::

    text, labels, class ids   equal
    scores                    within SCORE_TOLERANCE
    boxes and polygons        overlap by at least MIN_OVERLAP
    vectors                   cosine similarity of at least MIN_COSINE

It compares two runs of a model with each other, not with the truth: an answer
that differs may be the better one.
"""

import base64
from collections.abc import Mapping, Sequence
from typing import cast

import numpy as np
import numpy.typing as npt

SCORE_TOLERANCE = 0.05
"""Largest difference of a score; 16-bit floats changed those of the rerankers by up to 0.05."""

MIN_OVERLAP = 0.9
"""Least intersection over union of two boxes."""

MIN_COSINE = 0.999
"""Least cosine similarity of two vectors."""

_REGIONS = ("box", "polygon")
# `mask` has another number of points after a change of one pixel, and its box is
# compared anyway. `top` holds the runners-up of a classifier, whose tiny scores
# trade places all the time.
_IGNORED = ("mask", "top")


def count_same(answers: Sequence[object | None], others: Sequence[object | None]) -> tuple[int, int]:
    """Count the inputs with the same answer in two runs.

    Parameters
    ----------
    answers : Sequence[object | None]
        Answers to compare with; ``None`` where the request failed.
    others : Sequence[object | None]
        Answers to the same inputs, in the same order.

    Returns
    -------
    tuple[int, int]
        Inputs with the same answer, and inputs compared. Those that already
        failed in `answers` are left out; those that failed only in `others`
        count as different.

    Examples
    --------
    >>> count_same([{"label": "cat"}, {"label": "dog"}, None], [{"label": "cat"}, None, None])
    (1, 2)
    """
    pairs = [(answer, other) for answer, other in zip(answers, others, strict=True) if answer is not None]
    return sum(is_same(answer, other) for answer, other in pairs), len(pairs)


def is_same(answer: object, other: object, name: str = "") -> bool:
    """Compare two values of an answer.

    Parameters
    ----------
    answer : object
        Parsed JSON.
    other : object
        Parsed JSON of the other run.
    name : str
        Key the values have in the object around them; it tells a box from
        any other list of numbers.

    Returns
    -------
    bool
        Whether they say the same. The order of objects in a list does not
        count: detections are sorted by scores, which differ slightly.

    Examples
    --------
    >>> cat, dog = ({"label": label, "score": 0.9, "box": [0, 0, 100, 100]} for label in ("cat", "dog"))
    >>> is_same([cat, dog], [dog, {**cat, "score": 0.88, "box": [1, 0, 100, 101]}])
    True
    >>> is_same([cat, dog], [cat])
    False
    """
    if isinstance(answer, dict) and isinstance(other, dict):
        return _is_same_object(cast(Mapping[str, object], answer), cast(Mapping[str, object], other))
    if name == "embedding":
        return _cosine(_vector(answer), _vector(other)) >= MIN_COSINE
    if isinstance(answer, list) and isinstance(other, list):
        return _is_same_list(cast(list[object], answer), cast(list[object], other), name)
    # Whole numbers are ids, positions in a text, and predicted classes.
    if isinstance(answer, int | float) and isinstance(other, int | float) and float in (type(answer), type(other)):
        # Some rerankers return scores far outside 0 to 1.
        return abs(answer - other) <= max(SCORE_TOLERANCE, 0.01 * abs(answer))
    return answer == other


def _is_same_object(answer: Mapping[str, object], other: Mapping[str, object]) -> bool:
    """Compare two JSON objects key by key.

    Parameters
    ----------
    answer : Mapping[str, object]
        One object.
    other : Mapping[str, object]
        The other one.

    Returns
    -------
    bool
        Whether they have the same keys and say the same.
    """
    return answer.keys() == other.keys() and all(
        is_same(value, other[name], name) for name, value in answer.items() if name not in _IGNORED
    )


def _is_same_list(answer: list[object], other: list[object], name: str) -> bool:
    """Compare two JSON arrays.

    Parameters
    ----------
    answer : list[object]
        One array.
    other : list[object]
        The other one.
    name : str
        Key of the arrays.

    Returns
    -------
    bool
        Whether they say the same.
    """
    if name in _REGIONS:
        return _overlap(_bounds(answer), _bounds(other)) >= MIN_OVERLAP
    if len(answer) != len(other):
        return False
    if not all(isinstance(value, dict) for value in (*answer, *other)):
        return all(is_same(value, twin) for value, twin in zip(answer, other, strict=True))
    left = list(other)
    for value in answer:
        twin = next((index for index, candidate in enumerate(left) if is_same(value, candidate)), None)
        if twin is None:
            return False
        del left[twin]
    return True


def _bounds(region: list[object]) -> tuple[float, float, float, float]:
    """Find the upright box around a region.

    Parameters
    ----------
    region : list[object]
        ``[x1, y1, x2, y2]``, or a list of points ``[x, y]``.

    Returns
    -------
    tuple[float, float, float, float]
        ``x1, y1, x2, y2``.
    """
    points = np.asarray(region, dtype=np.float64).reshape(-1, 2)
    (x1, y1), (x2, y2) = points.min(axis=0), points.max(axis=0)
    return float(x1), float(y1), float(x2), float(y2)


def _overlap(box: tuple[float, float, float, float], other: tuple[float, float, float, float]) -> float:
    """Compute the intersection over union of two boxes.

    Parameters
    ----------
    box : tuple[float, float, float, float]
        ``x1, y1, x2, y2``.
    other : tuple[float, float, float, float]
        The other box.

    Returns
    -------
    float
        From 0 to 1; 1 for equal boxes, also without an area.
    """
    if box == other:
        return 1.0
    width = min(box[2], other[2]) - max(box[0], other[0])
    height = min(box[3], other[3]) - max(box[1], other[1])
    if width <= 0 or height <= 0:
        return 0.0
    areas = sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in (box, other))
    return width * height / (areas - width * height)


def _vector(value: object) -> npt.NDArray[np.float64]:
    """Read an embedding.

    Parameters
    ----------
    value : object
        List of numbers, or base64 of little-endian 32-bit floats.

    Returns
    -------
    npt.NDArray[np.float64]
        The vector.
    """
    if isinstance(value, str):
        return np.frombuffer(base64.b64decode(value), dtype="<f4").astype(np.float64)
    return np.asarray(value, dtype=np.float64)


def _cosine(vector: npt.NDArray[np.float64], other: npt.NDArray[np.float64]) -> float:
    """Compute the cosine similarity of two vectors.

    Parameters
    ----------
    vector : npt.NDArray[np.float64]
        One vector.
    other : npt.NDArray[np.float64]
        The other one.

    Returns
    -------
    float
        From -1 to 1; 0 for vectors of different lengths or without a
        direction, such as those with NaN from an overflow.
    """
    if vector.shape != other.shape:
        return 0.0
    lengths = float(np.linalg.norm(vector) * np.linalg.norm(other))
    return float(vector @ other) / lengths if lengths > 0 else 0.0
