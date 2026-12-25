"""Results as a person reads them in a terminal.

They are shown by their shape, as in the playground: ``text`` is text, ``top``
and other lists of objects are tables, and anything unknown is JSON. So models
of one's own need nothing extra.
"""

import json
import traceback
from collections.abc import Mapping, Sequence
from typing import cast

from rich.console import Console, RenderableType
from rich.table import Table
from rich.text import Text

from anybatch.console.session import Result, Session, Summary
from anybatch.errors import AnyBatchError, StageError

# On every entry; they say nothing new to the person who ran the model.
_HEAD = frozenset({"index", "object", "width", "height"})
# Too long for a table, or a number behind a name that is there already.
_HIDDEN_COLUMNS = frozenset({"mask", "polygon", "label_id"})
_SHOWN_NUMBERS = 6


def show_result(console: Console, result: Result, *, has_name: bool = False) -> None:
    """Print one result.

    Parameters
    ----------
    console : Console
        Where to print.
    result : Result
        The result.
    has_name : bool
        Whether to say which input it is for. For several inputs; the stack
        of an error is then left out, or it would be repeated for each.
    """
    if has_name:
        name = f"#{result.index + 1}" if result.item.path is None else str(result.item.path)
        console.print(Text(name, "bold"), soft_wrap=True)
    if result.error is not None:
        view: RenderableType = describe_error(result.error, with_stack=not has_name)
    else:
        view = describe(result.entry)
    # soft_wrap: recognized text must be copied and saved as it is.
    console.print(view, soft_wrap=isinstance(view, Text))


def describe_summary(summary: Summary) -> Text:
    """Say how a run went.

    Parameters
    ----------
    summary : Summary
        Counts and time.

    Returns
    -------
    Text
        For example ``212 ms``, or ``80 inputs in 1.6 s, 50 per second``.
    """
    duration = f"{summary.seconds * 1000:.0f} ms" if summary.seconds < 1 else f"{summary.seconds:.1f} s"
    if summary.count == 1:
        return Text(duration, "dim")
    text = Text(
        f"{summary.count} inputs in {duration}, {format_speed(summary.count / summary.seconds)} per second", "dim"
    )
    return text.append(f", {summary.failed} failed", "red") if summary.failed else text


def format_speed(speed: float) -> str:
    """Write a number of inputs per second.

    Parameters
    ----------
    speed : float
        Inputs per second.

    Returns
    -------
    str
        Three digits at most below 100, whole numbers above.
    """
    return f"{speed:.3g}" if speed < 100 else f"{speed:.0f}"


def describe(entry: Mapping[str, object]) -> RenderableType:
    """Choose how to show one result.

    Parameters
    ----------
    entry : Mapping[str, object]
        Entry of ``data``.

    Returns
    -------
    RenderableType
        Text or a table.
    """
    fields = {name: value for name, value in entry.items() if name not in _HEAD}
    text, top, embedding = fields.get("text"), fields.get("top"), fields.get("embedding")
    if isinstance(text, str):
        return Text(text) if text else Text("No text found.", "dim")
    if _is_table(top) and top:
        return _table(top)
    if isinstance(embedding, list):
        start = ", ".join(_format(value) for value in embedding[:_SHOWN_NUMBERS])
        return Text(f"{len(embedding)} numbers: {start}{', …' if len(embedding) > _SHOWN_NUMBERS else ''}")
    if len(fields) == 1:
        (value,) = fields.values()
        if _is_table(value):
            return _table(value) if value else Text("Nothing found.", "dim")
        if isinstance(value, str | int | float):
            return Text(str(value))
    shown = fields["output"] if fields.keys() == {"output"} else fields
    return Text(json.dumps(shown, ensure_ascii=False, indent=2))


def describe_error(error: Exception, *, with_stack: bool = True) -> Text:
    """Explain why there is no result.

    Parameters
    ----------
    error : Exception
        What the engine or the model raised.
    with_stack : bool
        Whether to print the stack if the code of the model failed: the
        person at the terminal is often its author.

    Returns
    -------
    Text
        The message, after the stack.
    """
    text = Text()
    is_expected = isinstance(error, AnyBatchError | OSError) and not isinstance(error, StageError)
    if with_stack and not is_expected:
        _ = text.append("".join(traceback.format_exception(error.__cause__ or error)), "dim")
    return text.append(f"Error: {str(error) or type(error).__name__}", "red")


def show_params(console: Console, session: Session) -> None:
    """Print the parameters of the model with their values.

    Parameters
    ----------
    console : Console
        Where to print.
    session : Session
        Has the values that were changed.
    """
    fields = session.engine.model.params_type.model_fields
    if not fields:
        console.print("The model has no parameters.")
        return
    table = Table(box=None, pad_edge=False, header_style="dim")
    for heading in ("parameter", "value", "default", ""):
        table.add_column(heading)
    for name, field in fields.items():
        default = "required" if field.is_required() else format_param(field.get_default(call_default_factory=True))
        is_changed = name in session.params
        value = format_param(session.params[name]) if is_changed else ("" if field.is_required() else default)
        table.add_row(
            Text(name, "cyan"),
            Text(value, "bold" if is_changed else ""),
            Text(default, "dim"),
            Text(field.description or "", "dim"),
        )
    console.print(table)


def format_param(value: object) -> str:
    """Write a value as it is typed in ``/set``.

    Parameters
    ----------
    value : object
        Text that was typed, or a default.

    Returns
    -------
    str
        For example ``"0.25"`` or ``"[0, 5]"``.
    """
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)


def _is_table(value: object) -> bool:
    """Tell whether a value can be shown as a table.

    Parameters
    ----------
    value : object
        Field of a result.

    Returns
    -------
    bool
        Whether it is a list of objects; an empty list counts.
    """
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)


def _table(value: object) -> Table:
    """Lay out a list of objects, one per row.

    Parameters
    ----------
    value : object
        A list for which :func:`_is_table` holds; not empty.

    Returns
    -------
    Table
        A column for each field, without headings: labels, scores, and boxes
        explain themselves.
    """
    rows = cast(Sequence[Mapping[str, object]], value)
    names = [name for name in dict.fromkeys(name for row in rows for name in row) if name not in _HIDDEN_COLUMNS]
    table = Table(box=None, show_header=False, pad_edge=False)
    for name in names:
        table.add_column(style="cyan" if name == "label" else None, justify="right" if name == "score" else "left")
    for row in rows:
        table.add_row(*(Text(_format(row.get(name), is_score=name == "score")) for name in names))
    return table


def _format(value: object, *, is_score: bool = False) -> str:
    """Write a value briefly.

    Parameters
    ----------
    value : object
        Value from JSON.
    is_score : bool
        Whether it is a score, which gets two digits.

    Returns
    -------
    str
        Numbers rounded, coordinates to whole pixels; empty for ``None``.
    """
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.2f}" if is_score else f"{value:.4g}"
    if isinstance(value, list) and value and all(isinstance(part, int | float) for part in value):
        return f"[{', '.join(f'{part:.0f}' for part in value)}]"
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
