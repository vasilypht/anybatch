# Typing and third-party boundaries

See [typing examples](typing-examples.md) for typed signatures, structured results, and validation at a boundary.

## Typing

- **MUST** Explicitly annotate parameters and return types of new public functions, methods, and entry points, including `-> None` where appropriate. Annotate internal function boundaries when their contract is meaningful. Let the checker infer obvious local types.
- **MUST** Make collection annotations describe their contents. Use `list[DetectedField]`, `dict[str, float]`, or a precise union when multiple element types are valid. Use a named record for a known shape with distinct fields. Use `TypedDict` for a dictionary-shaped contract with known keys, a dataclass for internal structured data, and Pydantic when the model should validate external data at runtime.
- **MUST** Avoid explicit `Any`. Use `object` for opaque values and the recursive alias below for arbitrary JSON. Contain third-party `Any` at the receiving boundary by annotating, validating, or explicitly narrowing it. An annotation or cast does not validate inputs at runtime.
- **MUST** Distinguish nullability from omission. Use `T | None` when `None` is valid, a default when a function argument or Pydantic field may be omitted, and `NotRequired[T]` when a `TypedDict` key may be absent. In Pydantic v2, a nullable field without a default remains required.
- **MUST** On Python 3.12+, use native annotations and quote specific forward references where needed. Omit `from __future__ import annotations`. Check compatibility first on older targets.
- **MUST** Mark overrides with `typing.override` on 3.12+, nearest to `def` under wrapper decorators such as `@asynccontextmanager`. Explicitly annotate instance attributes assigned in `__init__`, including attributes initialized to `None`.
- **MUST** Annotate yield-based context managers with `AsyncGenerator[T, None]` or `Generator[T, None, None]` as appropriate. For other generators, annotate the actual yield, send, and return types.
- **MUST** Respect invariance of mutable containers. Prefer `Iterable[T]` for iteration, `Sequence[T]` for indexing, and `Mapping[K, V]` for key lookup when an input only needs that read interface. Use concrete types for newly returned collections when they are part of the contract. Make a new explicitly widened list when mutation requires one.
- **MUST** Use explicit string concatenation or a single string literal. Check commas between neighboring string-valued collection items and arguments.
- **SHOULD** Prefer PEP 695 generic syntax on 3.12+, including bounds (`T: Base`) and constraints (`T: (str, bytes)`). Preserve older syntax when the minimum supported Python version requires it.
- **SHOULD** Use `@overload` when the argument types or literal values let the caller determine the return type. Cover supported call forms, including relevant defaults and non-literal arguments. Keep one implementation compatible with all overloads. Use a union return type alone when the result type cannot be inferred from the arguments.
- **SHOULD** Use a string-valued enum for finite statuses, preserving the project's public representation.

```python
type JSONValue = str | int | float | bool | None | list[JSONValue] | dict[str, JSONValue]
```

## Third-party boundaries

- **MUST** Inspect dependency types before adding workarounds. Check for `py.typed`, usable stubs, and the actual API signatures. Use the library's types when they cover the interface you need. Keep untyped-library adaptations at the boundary.
- **MUST** Validate data of unknown shape at the boundary, or normalize it there with runtime checks that establish the shape callers need.
- **SHOULD** Describe a known, untyped interface with a narrow `Protocol` that covers only the members callers use.
- **MUST** Use `cast()` only when the documented API contract or the way the object was constructed establishes the asserted type. Use a local `# pyright: ignore[reportRuleName]` only as a last resort with the reason. Avoid hiding a single issue by weakening a project-wide diagnostic.
- **MUST** Pass typed keyword arguments explicitly when assembling a third-party constructor call. Avoid generic `dict[str, object]` unpacking that loses parameter types.
- **MUST** Handle the variants declared by the static type. Narrow explicitly using a supported runtime check or normalize the result at the boundary.
- **MUST** Handle meaningful return values. When intentionally discarding an otherwise flagged result, use `_ = ...` with a short reason.
- **SHOULD** Use the declaring class's public API or subclass access to a protected member. For necessary cross-class access use a specific, justified local suppression. Preserve private or protected naming when it remains meaningful.
