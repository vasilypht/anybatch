# Design and structure

## Naming and project structure

- **SHOULD** Use `PascalCase` for classes, `snake_case` for functions, methods, variables, and attributes, and `UPPER_SNAKE_CASE` for constants and enum members. Follow existing project conventions and preserve public names and serialized values unless the task calls for changing them.
- **SHOULD** Name classes for their role (`OcrPipeline`, `FieldDetectionSettings`), use verbs for functions that perform actions (`detect_fields`), and name booleans as predicates (`is_ready`, `has_results`, `should_retry`). Include units where ambiguity matters (`timeout_seconds`). Use short lowercase module and package names that describe their responsibility (`field_detection.py`, `ocr`).
- **SHOULD** Start a small standalone script or CLI in one file. Keep argument handling and terminal output at the entry point. Extract the operation into a function when it needs independent testing or reuse.
- **SHOULD** Group service code by feature when a project has multiple workflows. Keep HTTP and queue mechanics at their entry points and reuse workflow logic when both entry points run the same process. Create subpackages when they have code with a shared responsibility.
- **SHOULD** Prefer `src/<package>/` and a separate `tests/` directory for new installable libraries and CLI packages. Follow the existing layout when editing an established project.

## Readability and replaceable components

- **SHOULD** Keep workflow functions readable as a sequence of steps at a consistent level of detail. Extract a step when it has a clear name and contract. Group class methods around one responsibility. Separate operations that change independently, such as building a search index and answering a query.
- **SHOULD** When implementations need to be interchangeable, define the contract from the caller's needs. Use application-owned types at that boundary and translate provider-specific inputs and outputs inside the adapter. Select the implementation where the application is assembled and pass it to its caller. Use a callable for a single function or a narrow `Protocol` when a named interface helps.
- **SHOULD** Specify successful outcomes, expected absence, and failures that require a different caller action. Reuse an application exception when it fits. Introduce a distinct exception type when callers need to handle that condition separately. Translate known provider errors at the adapter boundary and preserve the original cause with `raise ... from exc`.
- **SHOULD** Run the same contract tests against each implementation through the caller-facing interface. Cover meaningful success and failure cases, including ordering, limits, and empty results when relevant. See the [retrieval example](adapter-example.md).
- **MUST** Rename symbols by reference or with targeted identifier-boundary edits. Check callers, tests, and documentation for stale or accidentally merged references.
