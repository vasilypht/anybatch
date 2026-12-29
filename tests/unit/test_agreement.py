"""When two answers count as the same."""

import base64
import struct

import pytest

from anybatch.agreement import is_same

CAT = {"label": "cat", "label_id": 15, "score": 0.9, "box": [10.0, 10.0, 110.0, 110.0]}
LINE = {"text": "TOTAL 12.50", "score": 0.8, "polygon": [[37, 63], [281, 63], [281, 107], [37, 107]]}
ENTITY = {"label": "PER", "text": "Ann", "score": 0.99, "start": 0, "end": 3}


def packed(*numbers: float) -> str:
    return base64.b64encode(struct.pack(f"<{len(numbers)}f", *numbers)).decode()


@pytest.mark.parametrize(
    ("answer", "other", "expected"),
    [
        pytest.param(CAT, {**CAT, "score": 0.87, "box": [10.5, 10.0, 111.0, 109.0]}, True, id="small shift"),
        pytest.param(CAT, {**CAT, "score": 0.7}, False, id="another score"),
        pytest.param(CAT, {**CAT, "box": [40.0, 10.0, 140.0, 110.0]}, False, id="box elsewhere"),
        pytest.param(CAT, {**CAT, "label": "dog"}, False, id="another class"),
        pytest.param([CAT, CAT], [CAT], False, id="fewer objects"),
        pytest.param([], [CAT], False, id="new object"),
        pytest.param([CAT, LINE], [LINE, CAT], True, id="another order"),
        pytest.param({**CAT, "mask": {"points": [1]}}, {**CAT, "mask": {"points": []}}, True, id="mask outline"),
        pytest.param(LINE, {**LINE, "polygon": [[38, 63], [281, 64], [281, 107], [37, 107]]}, True, id="line"),
        pytest.param(LINE, {**LINE, "text": "TOTAL 12.60"}, False, id="another character"),
        pytest.param(ENTITY, {**ENTITY, "end": 4}, False, id="another end of an entity"),
        pytest.param({"index": 1, "relevance_score": 120.0}, {"index": 1, "relevance_score": 121.0}, True, id="logit"),
        pytest.param({"embedding": [1.0, 0.0]}, {"embedding": [0.999, 0.01]}, True, id="close vectors"),
        pytest.param({"embedding": [1.0, 0.0]}, {"embedding": [0.9, 0.3]}, False, id="other vectors"),
        pytest.param({"embedding": packed(1, 0)}, {"embedding": packed(0.999, 0.01)}, True, id="base64"),
        pytest.param({"embedding": [1.0, 0.0]}, {"embedding": [float("nan"), 0.0]}, False, id="overflow"),
        pytest.param(1, 2, False, id="another predicted class"),
        pytest.param(1.0, 1, True, id="whole score"),
        pytest.param("a", None, False, id="nothing"),
    ],
)
def test_answers_are_compared_as_a_client_would(answer: object, other: object, expected: bool) -> None:
    assert is_same(answer, other) is expected
