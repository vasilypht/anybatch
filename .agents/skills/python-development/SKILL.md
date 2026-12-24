---
name: python-development
description: Write, refactor, and review Python code using the user's development standards. Use by default for Python implementation, bug fixes, type-checking, tests, dependency changes, and code reviews, including small changes.
---

# Python development

Use the repository's AGENTS.md, supported Python version, tooling configuration, and normal commands. Default to Python 3.12+, uv, Ruff, and Pyright in `standard` mode (Pylance in the editor) when a project leaves those decisions open.

Before editing or reviewing Python, read the standards that apply to the change:

| Standard | Read when |
| --- | --- |
| [Design and structure](references/design.md) | Always: naming, layout, readable workflows, contracts, and errors. |
| [Typing and third-party boundaries](references/typing.md) | Code is added or signatures change, or data comes from a library or outside the process. |
| [Security](references/security.md) | The change handles requests, files, external data, credentials, authorization, outbound calls, or personal data. Always in a review. |
| [Tests and fakes](references/testing.md) | Tests or fakes are written or changed, including a regression test for a fix; unit versus integration tests. Worked [test examples](references/testing-examples.md). |
| [I/O, resources, configuration, and time](references/io-and-runtime.md) | Network or disk I/O, async code, background tasks, retries, settings, dates, or times. |
| [Databases and migrations](references/databases.md) | Queries, transactions, schema, or migrations. |
| [Tools, dependencies, and documentation](references/tooling.md) | Dependencies, tool configuration, docstrings, logging, or CLI frameworks. |

For new projects, merge the [tool defaults](assets/pyproject.toml) for Ruff, Pyright, and pydoclint into `pyproject.toml`, align `target-version` and `pythonVersion` with the minimum supported Python version, and add `pyright` and `pydoclint` as development dependencies. Apply the same Ruff style when writing standalone scripts and Python snippets. Use existing tooling configuration and local conventions for code intended for an existing project.

See [Python examples](references/python-examples.md) when writing a small Typer CLI or sharing workflow logic between HTTP and queue entry points.
See [Typing examples](references/typing-examples.md) when designing typed signatures, structured results, or external data boundaries.
See the [retrieval adapter example](references/adapter-example.md) when a caller needs to switch providers.

## Decide the scope

- Keep requests for discussion, design options, or review read-only. Treat a direct implementation or fix request as authorization for the requested edits.
- Resolve routine choices from the repository and the task: what existing conventions or rules already decide, and options that differ only mechanically. Bring design and implementation choices with real trade-offs to the user before implementing them, as options with a recommendation, following `discuss-project-decisions` when it is installed. Ask before a scope or compatibility change.
- Fix regressions and inconsistencies in the affected data path. Report unrelated issues separately and keep their fixes out of the requested change.
- Apply MUST rules to changed code. Use SHOULD rules as strong defaults and call out consequential deviations. Surface any unresolved conflict between mandatory rules.

## Implement or review

1. Inspect the existing entry points, types, tests, dependency declarations, and project commands. Confirm the minimum Python version before using version-specific syntax.
2. Check the full path affected by the change, including validation boundaries, callers, persistence, and tests as applicable. Preserve established public behavior and support for existing data unless the request changes them.
   Fix problems where the affected behavior is owned. Reuse existing logic when it fits. Add a layer or abstraction only when it has a concrete responsibility needed by the task, such as enforcing a shared external API contract.
   For operations that can be retried, interrupted, or executed concurrently, check the applicable cases, including overlapping attempts on the same item. If the operation requires a single winner, use the existing store's atomic claim or uniqueness mechanism. When a failure or race can lose data or duplicate an external effect, address it and test the failing scenario. A concurrency regression test should exercise overlapping attempts.
3. Follow repository conventions for type checking and dependency management. Use the standards for untyped dependencies, adapter fakes, docstrings, and service versus library packaging.
4. For a review, report actionable findings with severity, file and line, and the behavior that breaks. Prioritize correctness, security, data integrity, typing contracts, and gaps in verification.

## Verify implementation

- Run the checks required by the repository. Where it leaves the scope open, choose checks based on the affected behavior and regression risk.
- For a localized change, run tests that cover the affected behavior and lint and formatting checks for the changed files. Run the project's type check when types or signatures change and the check is available. Include doctests for changed examples where the project uses them.
- For changes to shared components, public contracts, data schemas, or dependencies, run the full project checks, including unit tests, linting, formatting, and type checks for source and tests.
- Run integration tests (`uv run pytest -m integration`) when the change touches code that talks to a real service, such as queries, migrations, or an adapter, and the services are available. When they are not, report integration tests as not run and what they need.
- Use the repository's commands for the chosen scope. For a full run, prefer the repository's aggregate check target when available.
- When type checking is called for, use the project's command-line type check. Fix warnings reported in changed code, not only errors. If the project has none, you may run `uvx pyright` on the changed files without adding dependencies or configuration; report that it ran with default settings rather than the project's editor settings, and suggest adding a type check from the template. If it cannot run, report type checking as unverified.
- When docstrings or signatures change and the project configures `pydoclint`, run it on the changed files (`uv run pydoclint <files>`) and fix what it reports in changed code.
- Do not create project files, such as `pyproject.toml`, a lockfile, or tool configuration, only to run checks, including in a folder that has no project yet. Run tools with `uvx` or `uv run --with` instead, and suggest setting up the project from the template.
- Report exactly which checks passed, failed, or were blocked, with the cause where known. Use English for code, docstrings, comments, documentation, and embedded user-facing messages unless the project or user specifies another language.
