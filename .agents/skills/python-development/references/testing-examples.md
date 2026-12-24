# Test examples

The examples test a small reminder service. The code under test is in `app/reminders.py`:

```python
"""Find invoices that are overdue and due a payment reminder."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Protocol


@dataclass(frozen=True)
class Invoice:
    """An invoice as the reminder logic sees it.

    Attributes
    ----------
    id : int
        Invoice number.
    due : date
        Payment due date, in UTC.
    paid : bool
        Whether the invoice has been paid in full.
    """

    id: int
    due: date
    paid: bool


class InvoiceStore(Protocol):
    """Read access to invoices; the PostgreSQL store and test fakes implement it."""

    def unpaid(self) -> list[Invoice]:
        """Return every invoice that is not paid, in any order.

        Returns
        -------
        list[Invoice]
            Unpaid invoices; empty when there are none.
        """
        ...


class ReminderSent(Exception):
    """A reminder for this invoice was already sent today."""


def overdue(store: InvoiceStore, *, grace_days: int, now: Callable[[], datetime]) -> list[int]:
    """Return ids of unpaid invoices more than `grace_days` past due, oldest first.

    Parameters
    ----------
    store : InvoiceStore
        Source of unpaid invoices.
    grace_days : int
        Days after the due date before an invoice counts as overdue; an
        invoice exactly `grace_days` late is not overdue yet.
    now : Callable[[], datetime]
        Clock returning an aware datetime; tests pass a fixed one.

    Returns
    -------
    list[int]
        Invoice ids, oldest due date first; empty when nothing is overdue.

    Raises
    ------
    ValueError
        If `grace_days` is negative.
    """
    if grace_days < 0:
        raise ValueError(f"grace_days must be >= 0, got {grace_days}")
    today = now().astimezone(UTC).date()
    late = [inv for inv in store.unpaid() if today - inv.due > timedelta(days=grace_days)]
    return [inv.id for inv in sorted(late, key=lambda inv: inv.due)]
```

## Unit test with a fake and an injected clock

`tests/unit/test_reminders.py`:

```python
from datetime import UTC, date, datetime

import pytest

from app.reminders import Invoice, overdue

NOW = datetime(2026, 3, 20, 9, 0, tzinfo=UTC)


class FakeStore:
    """In-memory `InvoiceStore` that serves the invoices it was built with.

    Parameters
    ----------
    *invoices : Invoice
        Invoices to serve, paid and unpaid.
    """

    def __init__(self, *invoices: Invoice) -> None:
        super().__init__()
        self._invoices = list(invoices)

    def unpaid(self) -> list[Invoice]:
        """Return the unpaid invoices among those given to the constructor.

        Returns
        -------
        list[Invoice]
            Unpaid invoices in construction order.
        """
        return [inv for inv in self._invoices if not inv.paid]


@pytest.mark.parametrize(
    ("due", "expected"),
    [
        pytest.param(date(2026, 3, 5), [1], id="15-days-late-is-overdue"),
        pytest.param(date(2026, 3, 6), [], id="exactly-14-days-is-within-grace"),
        pytest.param(date(2026, 3, 25), [], id="not-due-yet"),
    ],
)
def test_overdue_uses_grace_period(due: date, expected: list[int]) -> None:
    store = FakeStore(Invoice(id=1, due=due, paid=False))

    assert overdue(store, grace_days=14, now=lambda: NOW) == expected


def test_overdue_ignores_paid_invoices_and_sorts_oldest_first() -> None:
    store = FakeStore(
        Invoice(id=1, due=date(2026, 3, 1), paid=False),
        Invoice(id=2, due=date(2026, 2, 1), paid=False),
        Invoice(id=3, due=date(2026, 1, 1), paid=True),
    )

    assert overdue(store, grace_days=0, now=lambda: NOW) == [2, 1]


def test_overdue_rejects_negative_grace_days() -> None:
    with pytest.raises(ValueError, match="grace_days must be >= 0, got -1"):
        _ = overdue(FakeStore(), grace_days=-1, now=lambda: NOW)
```

What it shows:

- The clock is a parameter, so the test fixes "now" without patching `datetime` or sleeping.
- `FakeStore` implements the protocol in a few lines; no mock library is needed to fake a narrow interface.
- Cases that differ only in data share one test with readable `id`s, including the boundary on both sides.
- The error test checks the message part a caller or operator relies on.

## Integration test against the real database

`tests/integration/conftest.py`:

```python
import os
from collections.abc import Iterator

import psycopg
import pytest

# Every test in this directory needs PostgreSQL; `uv run pytest` deselects them.
pytestmark = pytest.mark.integration


@pytest.fixture
def conn() -> Iterator[psycopg.Connection]:
    """Open a connection to the test database inside a rolled-back transaction.

    Yields
    ------
    psycopg.Connection
        Connection whose changes are discarded after the test, so tests do
        not see each other's rows.
    """
    dsn = os.environ.get("TEST_DATABASE_URL")
    if not dsn:
        pytest.fail("Set TEST_DATABASE_URL, e.g. after `docker compose up -d postgres`.")
    with psycopg.connect(dsn) as connection, connection.transaction(force_rollback=True):
        yield connection
```

`tests/integration/test_pg_invoice_store.py`:

```python
from datetime import date

import psycopg
import pytest

from app.pg_store import PgInvoiceStore
from app.reminders import Invoice

pytestmark = pytest.mark.integration


def test_unpaid_returns_only_unpaid_rows(conn: psycopg.Connection) -> None:
    _ = conn.execute(
        "INSERT INTO invoices (id, due, paid) VALUES (1, '2026-03-01', false), (2, '2026-03-02', true)"
    )

    assert PgInvoiceStore(conn).unpaid() == [Invoice(id=1, due=date(2026, 3, 1), paid=False)]
```

What it shows:

- The marker is set once for the directory, so a new integration test cannot slip into the default run.
- A missing database fails with what to start, instead of skipping.
- Each test runs in a transaction that is rolled back, so tests do not depend on each other's rows.

## Async test

```python
import httpx
import pytest

from app.main import app


@pytest.mark.anyio
async def test_health_returns_ok() -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
```

`ASGITransport` calls the app in process, so this is a unit test: no server and no network.
