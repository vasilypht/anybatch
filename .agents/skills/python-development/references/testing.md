# Tests and fakes

See [test examples](testing-examples.md) for a unit test with an injected clock, an adapter fake, an integration test, and an async test.

## Unit and integration tests

| | Unit | Integration |
| --- | --- | --- |
| Talks to | Code under test, fakes, `tmp_path` | A real database, broker, or external API in a disposable instance |
| Location | `tests/unit/` | `tests/integration/`, marked `integration` |
| Runs | `uv run pytest`, by default, on every change | `uv run pytest -m integration`, when the change touches that boundary and the services are available |
| Speed | Milliseconds per test, no network | Seconds; may need `docker compose up` or credentials |

- **MUST** Keep unit tests free of network access, real services, and files outside `tmp_path`. Replace external services with fakes at the adapter boundary.
- **MUST** Mark every test that needs a real service with `@pytest.mark.integration`, or put `pytestmark = pytest.mark.integration` in the module or the integration directory's `conftest.py`. The template's pytest settings deselect them by default.
- **MUST** Make an integration test fail, not skip, when it runs and its service is unreachable, with a message that names what to start or set. A skip hides that the check did not run.
- **SHOULD** Test an adapter twice: unit tests with a fake for the code that uses it, and integration tests against the real service for the adapter itself, using the same contract cases. See the [adapter example](adapter-example.md).
- **SHOULD** Name tests after the behavior and the condition: `test_overdue_invoice_gets_reminder_after_14_days`, not `test_invoice_2`.
- **SHOULD** Use the `anyio` pytest plugin for async tests (`@pytest.mark.anyio`); it ships with AnyIO, which FastAPI and Starlette already install. Keep an existing `pytest-asyncio` setup where the project has one.

## Test design

- **SHOULD** Exercise behavior through the entry point callers actually use and assert observable results or side effects. Assert internal calls or their order only when the interaction itself is part of the contract.
- **SHOULD** For a reproducible bug, add a test that fails for the reported reason before changing the code, then make it pass.
- **MUST** Keep tests deterministic and independent of execution order. Avoid real sleeps, the wall clock, unseeded randomness, and state shared between tests. Inject a clock, sleeper, or random generator, or use the test framework's controls for them.
- **SHOULD** Use `pytest.mark.parametrize` with readable `ids` for cases that differ only in data. Write separate tests when cases need different setup or assertions.
- **SHOULD** Keep fixtures small and explicit. Use the narrowest scope that keeps the suite fast, and function scope for anything a test mutates.
- **SHOULD** Assert the exception type and the part of the message or attributes callers rely on, for example `pytest.raises(NotFound, match="report 42")`.
- **SHOULD** Cover a validation boundary with a valid example and an invalid example for each rule that it enforces.

## Fakes and adapters

- **SHOULD** Keep service adapter constructors focused on the primitive connection or option values they need. Unpack configuration in the assembly layer.
- **SHOULD** Reuse an existing substitution seam for external clients. When none exists and tests need a substitute, a focused `_build_client()` method can allow swapping the client without recreating the rest of the adapter.
- **MUST** Check whether client creation is eager before writing the fake. If the base constructor calls the override, initialize the fake dependency before `super().__init__()` and briefly explain that order.
- **MUST** Use fakes for external services in unit tests. Keep real network or service integration tests explicitly separate. Avoid `Test` prefixes on fake classes when the test runner would collect them.
- **SHOULD** Test code that depends on a database against the same database engine as production, in a disposable instance or transaction, when the project provides one. An in-memory substitute of another engine can hide differences in SQL, types, and constraints.
