"""Models with the scikit-learn interface, saved with joblib or pickle.

Pipelines work, and so do the scikit-learn wrappers of XGBoost, LightGBM, and
CatBoost, if those packages are installed::

    anybatch serve model.joblib

One input is a row: a list of values in the order of the training data, or an
object with the columns by name.

! Loading such a file runs code stored in it. Serve only files you trust.
"""

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol, cast, override

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd

from anybatch.errors import InvalidInputError
from anybatch.model import Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.classification import ClassifyParams, describe_classes

# These models are usually faster than any wait for a fuller batch.
_MAX_BATCH_SIZE = 1024
_MAX_WAIT_MS = 0

type Value = int | float | str | bool | None
type Row = list[Value] | dict[str, Value]


class _Estimator(Protocol):
    """The part of the scikit-learn interface that is used here."""

    def predict(self, rows: object) -> npt.NDArray[np.generic]:
        """Predict a target for every row.

        Parameters
        ----------
        rows : object
            Array or data frame.

        Returns
        -------
        npt.NDArray[np.generic]
            One prediction per row.
        """
        ...


class _WithProbabilities(Protocol):
    """A classifier that knows how sure it is."""

    def predict_proba(self, rows: object) -> npt.NDArray[np.floating]:
        """Compute the probabilities of all classes for every row.

        Parameters
        ----------
        rows : object
            Array or data frame.

        Returns
        -------
        npt.NDArray[np.floating]
            Array of shape ``(rows, classes)``.
        """
        ...


@contextmanager
def _blaming_single_row(rows: list[list[Value]]) -> Generator[None, None, None]:
    """Report a value the model cannot read as the client's mistake.

    Models raise ``ValueError`` for a word in a numeric column, ``TypeError``
    for a number in a column of words, and ``OverflowError`` for a huge integer.
    In a batch it passes through, and the batcher then runs the rows separately.

    Parameters
    ----------
    rows : list[list[Value]]
        Rows of the batch.

    Yields
    ------
    None
        Nothing.

    Raises
    ------
    InvalidInputError
        Instead of such an error caused by a single row.
    """
    try:
        yield
    except (ValueError, TypeError, OverflowError) as exc:
        if len(rows) > 1:
            raise
        raise InvalidInputError("The model cannot read this row; check the types of its values.") from exc


class _Table:
    """Checks rows and puts them into the form the model was trained on.

    Parameters
    ----------
    estimator : _Estimator
        Fitted model.
    """

    def __init__(self, estimator: _Estimator) -> None:
        names = getattr(estimator, "feature_names_in_", None)
        self._names: list[str] | None = None if names is None else [str(name) for name in names]
        count = getattr(estimator, "n_features_in_", None)
        # CatBoost reports 0 after loading; then the model checks rows itself.
        self._count: int | None = int(count) if count else None

    def check(self, row: Row) -> list[Value]:
        """Order the values of a row, before it can spoil a batch.

        Parameters
        ----------
        row : Row
            Input of a request.

        Returns
        -------
        list[Value]
            Values in the order of the training data.

        Raises
        ------
        InvalidInputError
            If columns are missing, unknown, or too many.
        """
        if isinstance(row, dict):
            if self._names is None:
                raise InvalidInputError("The model was trained without column names; send a list of values.")
            missing = [name for name in self._names if name not in row]
            unknown = [name for name in row if name not in self._names]
            if missing or unknown:
                problems = [f"missing columns: {missing}"] if missing else []
                problems += [f"unknown columns: {unknown}"] if unknown else []
                raise InvalidInputError("; ".join(problems))
            return [row[name] for name in self._names]
        if self._count is not None and len(row) != self._count:
            raise InvalidInputError(f"The model expects {self._count} values, got {len(row)}.")
        return row

    def build(self, rows: list[list[Value]]) -> object:
        """Assemble a batch.

        Parameters
        ----------
        rows : list[list[Value]]
            Checked rows.

        Returns
        -------
        object
            A data frame if the model knows its columns, else an array.
            ``None`` becomes NaN, the missing value of data read from files.
        """
        if self._names is not None:
            frame = pd.DataFrame(rows, columns=self._names)
            # Most rows are complete, and this takes longer than the frame itself.
            if not any(None in row for row in rows):
                return frame
            # A column of nothing but None would otherwise keep it as an object.
            return frame.where(frame.notna(), np.nan)
        is_numeric = all(isinstance(value, int | float | None) for row in rows for value in row)
        return np.asarray(rows, dtype=float if is_numeric else object)


class SklearnClassifier(Model[Row, ClassifyParams]):
    """Classifies rows of a table.

    Parameters
    ----------
    estimator : _Estimator
        Fitted classifier.
    labels : list[str] | None
        Names to show instead of the classes the model was trained on, in the
        order of its ``classes_``.
    """

    task = "classify"

    def __init__(self, estimator: _Estimator, labels: list[str] | None = None) -> None:
        self._estimator: _Estimator = estimator
        self._table: _Table = _Table(estimator)
        classes = [str(name) for name in getattr(estimator, "classes_", [])]
        if labels is not None and len(labels) != len(classes):
            raise PresetError(f"The model has {len(classes)} classes {classes}, but there are {len(labels)} labels.")
        self._names: list[str] = labels or classes
        self._has_scores: bool = hasattr(estimator, "predict_proba")
        self._ids: dict[str, int] = {name: index for index, name in enumerate(classes)}

    @batched(max_batch_size=_MAX_BATCH_SIZE, max_wait_ms=_MAX_WAIT_MS)
    def forward(self, rows: list[list[Value]]) -> list[npt.NDArray[np.floating] | int]:
        """Classify a batch of rows.

        Parameters
        ----------
        rows : list[list[Value]]
            Checked rows.

        Returns
        -------
        list[npt.NDArray[np.floating] | int]
            Probabilities of every class, or only the number of the best class
            for a model without probabilities, such as ``LinearSVC``.
        """
        with _blaming_single_row(rows):
            table = self._table.build(rows)
            if self._has_scores:
                return list(np.asarray(cast(_WithProbabilities, self._estimator).predict_proba(table)))
            # CatBoost returns a column instead of a flat array.
            return [self._ids[str(name)] for name in np.asarray(self._estimator.predict(table)).reshape(-1)]

    @override
    async def run(self, item: Row, params: ClassifyParams) -> dict[str, object]:
        """Classify one row.

        Parameters
        ----------
        item : Row
            Values by position or by column name.
        params : ClassifyParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            The best class, and the runners-up under ``top``. ``score`` is
            ``None`` for a model without probabilities.
        """
        result = await self.forward(self._table.check(item))
        if isinstance(result, int):
            best = {"label": self._names[result], "label_id": result, "score": None}
            return {**best, "top": [best]}
        return describe_classes(result, self._names, params)


class SklearnPredictor(Model[Row, Params]):
    """Predicts numbers, or whatever ``predict`` returns.

    Parameters
    ----------
    estimator : _Estimator
        Fitted model.
    """

    task = "predict"

    def __init__(self, estimator: _Estimator) -> None:
        self._estimator: _Estimator = estimator
        self._table: _Table = _Table(estimator)

    @batched(max_batch_size=_MAX_BATCH_SIZE, max_wait_ms=_MAX_WAIT_MS)
    def forward(self, rows: list[list[Value]]) -> list[object]:
        """Predict a batch of rows.

        Parameters
        ----------
        rows : list[list[Value]]
            Checked rows.

        Returns
        -------
        list[object]
            A number for each row, or a list for several targets.
        """
        with _blaming_single_row(rows):
            return np.asarray(self._estimator.predict(self._table.build(rows))).tolist()

    @override
    async def run(self, item: Row, params: Params) -> object:
        """Predict one row.

        Parameters
        ----------
        item : Row
            Values by position or by column name.
        params : Params
            None are supported.

        Returns
        -------
        object
            The prediction.
        """
        return await self.forward(self._table.check(item))


def create(weights: str, *, labels: list[str] | None = None) -> SklearnClassifier | SklearnPredictor:
    """Load the file and create the model that fits it.

    Parameters
    ----------
    weights : str
        File saved with ``joblib.dump`` or ``pickle.dump``.
    labels : list[str] | None
        Names of the classes, for a classifier trained on numbers.

    Returns
    -------
    SklearnClassifier | SklearnPredictor
        Ready model; there is nothing left for ``load`` to do.

    Raises
    ------
    PresetError
        If the file is missing or holds something else, or `labels` is given
        for a model that is not a classifier.
    """
    if not Path(weights).is_file():
        raise PresetError(f"There is no file {weights}.")
    loaded: object = joblib.load(weights)
    if not callable(getattr(loaded, "predict", None)):
        raise PresetError(f"{weights} holds a {type(loaded).__name__}, which has no predict method.")
    estimator = cast(_Estimator, loaded)
    if len(cast(Sequence[object], getattr(loaded, "classes_", ()))):
        return SklearnClassifier(estimator, labels)
    if labels is not None:
        raise PresetError("--labels is for classifiers; this model predicts values.")
    return SklearnPredictor(estimator)
