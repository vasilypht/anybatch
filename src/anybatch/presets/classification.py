"""What the classification presets have in common: parameters and results."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from pydantic import Field

from anybatch.model import Params

# With --fast-decode, an image keeps this many times more pixels per side than the
# network takes. On 128 photos of 12 megapixels, mAP50 of yolo11m was 0.784 with the
# margin, as without the option, but 0.770 without the margin. Scores of resnet50
# changed by 0.02 with it and by 0.04 without.
DECODE_MARGIN = 2


class ClassifyParams(Params):
    """Parameters of a classification request.

    Attributes
    ----------
    top_k : int
        Number of classes in ``top``; fewer if the model has fewer.
    """

    top_k: int = Field(5, ge=1, le=1000, description="Number of best classes to return.")


def describe_classes(
    probabilities: npt.NDArray[np.floating], names: Sequence[str], params: ClassifyParams
) -> dict[str, object]:
    """Rank the classes of one input.

    Parameters
    ----------
    probabilities : npt.NDArray[np.floating]
        Probability of every class.
    names : Sequence[str]
        Name of every class, in the same order.
    params : ClassifyParams
        Parameters of the request.

    Returns
    -------
    dict[str, object]
        The best class, and the ``top_k`` best ones under ``top``. Equal
        probabilities keep the order of the classes.

    Examples
    --------
    >>> result = describe_classes(np.array([0.2, 0.8]), ["cat", "dog"], ClassifyParams(top_k=1))
    >>> result["label"], result["score"], len(result["top"])
    ('dog', 0.8, 1)
    """
    order = np.argsort(-probabilities, kind="stable")[: params.top_k]
    top = [
        {"label": names[index], "label_id": int(index), "score": round(float(probabilities[index]), 4)}
        for index in order
    ]
    return {**top[0], "top": top}
