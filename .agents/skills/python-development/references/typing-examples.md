# Typing examples

The blocks are fragments of larger modules, so they leave out module docstrings; every class and function in them is documented as it would be in the project.

## Preserve the element type

Use `Sequence[T]` when the function needs indexing. The caller retains the element type in the result.

```python
from collections.abc import Sequence


def first_item[T](items: Sequence[T]) -> T | None:
    """Return the first element of `items`, or ``None`` when it is empty.

    Parameters
    ----------
    items : Sequence[T]
        Any indexable sequence; it is not copied.

    Returns
    -------
    T | None
        The first element, with the caller's element type preserved, or
        ``None`` for an empty sequence.
    """
    return items[0] if items else None
```

## Validate a response at the boundary

This example models the response from an illustrative NER service. Accept raw data as `object`, validate once, and return a collection with a known element type. In Pydantic v2, the default lets callers omit `source` and the union also lets them pass `null`.

```python
from pydantic import BaseModel


class Entity(BaseModel):
    """One entity found by the NER service.

    Attributes
    ----------
    text : str
        The entity as it appears in the input text.
    label : str
        The service's label, such as ``"PER"`` or ``"ORG"``.
    source : str | None
        The model that produced it, when the service reports one.
    """

    text: str
    label: str
    source: str | None = None


class EntitiesResponse(BaseModel):
    """The service's response body.

    Attributes
    ----------
    entities : list[Entity]
        Entities in the order the service returned them.
    """

    entities: list[Entity]


def parse_entities(raw: object) -> list[Entity]:
    """Validate a decoded response body and return its entities.

    Parameters
    ----------
    raw : object
        The JSON-decoded body, before any validation.

    Returns
    -------
    list[Entity]
        The entities, in the service's order.

    Raises
    ------
    pydantic.ValidationError
        If the body does not match `EntitiesResponse`.
    """
    return EntitiesResponse.model_validate(raw).entities
```

## Use an overload when a flag changes the result type

Use the dataclass for internal structured data and `TypedDict` for the dictionary representation with known keys. The overloads cover the default, both literal flags, and a flag known only at runtime.

```python
from dataclasses import dataclass
from typing import Literal, TypedDict, overload


@dataclass(frozen=True)
class DetectedField:
    """A form field the detector found.

    Attributes
    ----------
    name : str
        Field name from the form schema.
    confidence : float
        Detector score between 0 and 1.
    """

    name: str
    confidence: float


class FieldPayload(TypedDict):
    """`DetectedField` as a JSON-ready dictionary.

    Attributes
    ----------
    name : str
        Field name from the form schema.
    confidence : float
        Detector score between 0 and 1.
    """

    name: str
    confidence: float


@overload
def build_field(name: str, confidence: float, *, as_payload: Literal[False] = False) -> DetectedField: ...


@overload
def build_field(name: str, confidence: float, *, as_payload: Literal[True]) -> FieldPayload: ...


@overload
def build_field(name: str, confidence: float, *, as_payload: bool) -> DetectedField | FieldPayload: ...


def build_field(name: str, confidence: float, *, as_payload: bool = False) -> DetectedField | FieldPayload:
    """Build a detected field as a dataclass or as a dictionary.

    Parameters
    ----------
    name : str
        Field name from the form schema.
    confidence : float
        Detector score between 0 and 1.
    as_payload : bool
        Return a `FieldPayload` dictionary instead of a `DetectedField`.

    Returns
    -------
    DetectedField | FieldPayload
        The field in the requested form; the overloads give callers the
        exact type when `as_payload` is a literal.
    """
    if as_payload:
        return {"name": name, "confidence": confidence}
    return DetectedField(name=name, confidence=confidence)
```

## Check that an UPDATE changed a row in SQLAlchemy

`Session.execute()` is typed as returning `Result`, which has no `rowcount`. Prefer `RETURNING`, supported by PostgreSQL, SQLite 3.35+, and MariaDB 10.5+, so the result is an ordinary typed scalar:

```python
from sqlalchemy import update
from sqlalchemy.orm import Session

from .models import Job


def claim(session: Session, job_id: int, worker_id: str) -> bool:
    """Mark a pending job as running for `worker_id`, if no one else did first.

    Parameters
    ----------
    session : Session
        Session whose transaction the caller commits.
    job_id : int
        The job to claim.
    worker_id : str
        Identifier of the claiming worker, stored on the job.

    Returns
    -------
    bool
        ``True`` if this call claimed the job; ``False`` if it was not
        pending, for example because another worker claimed it.
    """
    claimed_id = session.scalars(
        update(Job)
        .where(Job.id == job_id, Job.status == "pending")
        .values(status="running", worker_id=worker_id)
        .returning(Job.id)
    ).first()
    return claimed_id is not None
```

Where `RETURNING` is unavailable, such as MySQL, narrow the result with `isinstance` instead of `cast(CursorResult[Any], ...)`:

```python
from sqlalchemy import CursorResult, update
from sqlalchemy.orm import Session

from .models import Job


def claim(session: Session, job_id: int, worker_id: str) -> bool:
    """Mark a pending job as running for `worker_id`, if no one else did first.

    Parameters
    ----------
    session : Session
        Session whose transaction the caller commits.
    job_id : int
        The job to claim.
    worker_id : str
        Identifier of the claiming worker, stored on the job.

    Returns
    -------
    bool
        ``True`` if this call claimed the job; ``False`` if it was not
        pending, for example because another worker claimed it.

    Raises
    ------
    TypeError
        If the session does not return a `CursorResult`, so the row
        count cannot be read.
    """
    result = session.execute(
        update(Job).where(Job.id == job_id, Job.status == "pending").values(status="running", worker_id=worker_id)
    )
    # An UPDATE through Session.execute returns a CursorResult; the static type is the base Result.
    if not isinstance(result, CursorResult):
        raise TypeError(f"expected CursorResult, got {type(result).__name__}")
    return result.rowcount == 1
```
