# Python docstrings

Use NumPy-style docstrings. Follow an existing, consistent convention in the project if it uses another style.

## Which objects get which docstring

| Object | Docstring |
| --- | --- |
| Module, including a script | What it does and the decisions that shape it; see below. |
| Class with `__init__` | Summary, then `Parameters` for the constructor, `Raises` for what it rejects, `Attributes` for public attributes it sets, and behavior worth knowing. `__init__` gets no docstring of its own. |
| Dataclass, Pydantic model, `TypedDict`, named tuple | Summary, then `Attributes` for the fields, not `Parameters`, even though the fields are also constructor arguments. |
| Function or method, public or private | Summary, then `Parameters`, `Returns` or `Yields`, `Raises` as they apply. A small helper keeps them short but has them. |
| Dunder method with behavior (`__repr__`, `__call__`, `__enter__`, `__exit__`) | The same as a method. |
| Property, or a function without parameters or return value | One line is enough when it gives units or the format: "Nanoseconds since the block started." |
| Protocol or abstract method | The full contract: implementations rely on it. |

## Module docstring

- First line: what the module does, in one sentence.
- Then the decisions that shape it: what is the source of truth, what it deliberately does not do or guess, how data flows. A small diagram in a literal block (`::`) helps when several paths meet.
- Invariants and privacy or security rules that hold for the whole module, such as "message content is never logged here".
- For a script: how to run it, then `Examples` with real commands in a literal block, and `Notes` for surprising behavior of its tools.

## Function and class docstrings

- Write more than the name says. "Get the user." on `get_user()` is not a docstring; "Load the user by id from the primary database, bypassing the cache." is.
- Summary line in the imperative for an action ("Map an ONNX element type to a Triton data type."). A function that computes a value can describe the value instead ("``value`` with every NaN replaced by ``None``, at any depth."). Classes get a noun phrase. One line, ending with a period.
- Then, when it matters, a paragraph on behavior that is not obvious from the summary: guarantees such as "safe to call more than once", what happens on cancellation, a table of outcomes in a literal block.
- `Parameters`: each entry as `name : type`, with the type written exactly as in the annotation (`str`, not `str, optional`; say the default in the description), so the docstring reads on its own in rendered docs and `help()`. Then the meaning: units, allowed values, sentinels, and when a default changes behavior. Say when a parameter has a narrow use ("used only in the error message"). Where the project runs `pydoclint`, it checks that names, order, and types match the signature.
- `Returns` or `Yields`: the type as annotated, then the meaning of the result, its order, and what an empty result or `None` means and whether it is an error.
- `Raises`: each exception a caller may want to handle, with the condition that raises it. Not every exception that can pass through.
- `Attributes` for classes whose attributes are part of the interface.
- `Examples`: doctests that run, built from small literals, temporary files, or test helpers such as `structlog.testing.capture_logs`. For CLIs, show commands in a literal block instead. If an example needs a real external service, say so and do not write a doctest.
- `Notes`: rationale that does not fit the paragraph, such as a rejected library with its measured cost.

Markup: double backticks for literals and code (``"TYPE_INT64"``, ``config.json``), single backticks for parameter names (`onnx_path`), and `:func:`, `:class:`, `:meth:` for references to other objects.

## Comments

- Put a comment above a constant table or mapping that says what it covers and what to do when an entry is missing. Comment individual entries whose reason is not obvious.
- Put a comment above a non-obvious call or argument, such as `load_external_data=False`, with what it avoids and when it does not matter.
- In long modules, section comments such as `# --- context managers ---` are fine; do not add them to short ones.

## Example

```python
"""Read a dataset manifest and resolve its shard paths.

The manifest, not the directory listing, is the source of truth: a shard
that exists on disk but is missing from ``manifest.json`` is ignored, so a
half-written shard from an interrupted export is never read.

Paths in the manifest are relative to the manifest's own directory, so a
dataset can be moved or mounted elsewhere without rewriting it.
"""

import json
from pathlib import Path


class ManifestError(Exception):
    """The manifest is missing, unreadable, or refers to a shard that does not exist."""


def load_shards(manifest_path: Path, *, split: str = "train") -> list[Path]:
    """Return the shard files of `split`, in manifest order.

    Parameters
    ----------
    manifest_path : Path
        Path to ``manifest.json``. Shard paths inside it are resolved
        against its directory.
    split : str
        Split name as written in the manifest, e.g. ``"train"`` or ``"eval"``.
        Defaults to ``"train"``.

    Returns
    -------
    list[Path]
        Absolute shard paths in the order the manifest lists them, which is
        the order training reads them in. Empty when the split exists but
        has no shards yet.

    Raises
    ------
    ManifestError
        If the manifest is missing or is not valid JSON, if `split` is not
        in it, or if a listed shard does not exist.

    Examples
    --------
    >>> import tempfile
    >>> root = Path(tempfile.mkdtemp())
    >>> _ = (root / "a.parquet").write_bytes(b"")
    >>> _ = (root / "manifest.json").write_text('{"train": ["a.parquet"]}')
    >>> [path.name for path in load_shards(root / "manifest.json")]
    ['a.parquet']
    """
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"Cannot read {manifest_path}: {exc}") from exc
    if split not in manifest:
        raise ManifestError(f"Split {split!r} is not in {manifest_path}; known: {sorted(manifest)}.")
    shards = [(manifest_path.parent / name).resolve() for name in manifest[split]]
    missing = [path for path in shards if not path.is_file()]
    if missing:
        raise ManifestError(f"{len(missing)} shard(s) listed in {manifest_path} do not exist, e.g. {missing[0]}.")
    return shards


def _human_size(num_bytes: int) -> str:
    """Format a byte count the way the progress bar shows it: ``"1.5 GiB"``.

    Parameters
    ----------
    num_bytes : int
        Size in bytes; not negative.

    Returns
    -------
    str
        One decimal and a binary unit, up to GiB: ``"512.0 B"``, ``"1.5 GiB"``.
    """
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")
```
