# Tools, dependencies, and documentation

## Documentation and tools

- **MUST** Write NumPy-style docstrings for every module, class, function, and method, private ones included, with Parameters, Returns, Raises, Examples, and Notes as applicable; document constructor parameters in the class docstring. Ruff `D` and `pydoclint` in the tool defaults check this. Write parameter and return types as in the annotations, and let `pydoclint` check that they match. Follow `code-documentation` for what to write in them when it is installed. Use focused Mermaid diagrams in Markdown where they add clarity.
- **MUST** Explain non-obvious decisions and workarounds where they occur. Use comments to give the reason and enough context for a maintainer to understand it.
- **SHOULD** Use Ruff for lint, formatting, and import sorting when configured. Keep repository-approved tools if they differ.
- **SHOULD** Use existing structured logging with `structlog` or standard `logging` with lazy formatting and structured context when supported. Reserve `print` for intentional CLI output. Derive domain exceptions from a suitable application exception class where one exists.
- **SHOULD** Use Typer for a new CLI with subcommands or several options, and Rich for formatted terminal output such as tables and progress. For a one-off script with a few arguments, `argparse` from the standard library is enough. Preserve an existing CLI's framework when extending it. Use the standard library when the task or project requires a dependency-free CLI.
- **SHOULD** Before adding a dependency, check whether the standard library or an existing dependency covers the need. Check that the package is maintained, that its license allows the intended use, and whether it ships types or stubs. Add development-only tools to a development group.
- **MUST** Default to `uv add`, `uv sync`, and `uv run` for project dependencies and execution. Keep a repository's explicit packaging and container build workflows.
- **MUST** Identify whether the package is consumed as a library or deployed as a service. Give libraries compatible ranges in `project.dependencies`, with development-only dependency groups. A library lockfile can reproduce local development and CI. For deployed services, commit and use the lockfile without resolving again in production. Use functional groups where they reflect distinct execution contexts.

## Type checking

- **SHOULD** Give a new project a command-line type check that matches the editor: copy the `[tool.pyright]` section of the [template](../assets/pyproject.toml), which both Pylance and the pyright CLI read, add `pyright` as a development dependency, and run it as `uv run pyright` with the project's other checks.
- **SHOULD** Use the repository's Pylance or Pyright configuration in an existing project. Where the following diagnostics are not enabled, still review the corresponding behaviors.

The template sets `standard` mode and reports these diagnostics as warnings:

| Diagnostic | Review focus |
| --- | --- |
| `reportImplicitOverride` | Overrides without `@override` |
| `reportUnusedCallResult` | Discarded meaningful results |
| `reportPrivateUsage` | Cross-class protected access |
| `reportImplicitStringConcatenation` | Adjacent string literals and missing commas |
| `reportUnnecessaryTypeIgnoreComment` | Obsolete suppressions |
| `reportMissingSuperCall` | Base lifecycle calls needed for correctness |
| `reportCallInDefaultInitializer` | Calls and mutable objects evaluated once as defaults |
| `reportUnreachable` | Unreachable code |
| `reportDeprecated` | Use of deprecated APIs |
