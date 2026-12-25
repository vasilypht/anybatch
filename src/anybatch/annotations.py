"""Read the types a model author wrote in method signatures.

:mod:`anybatch.model` uses this to find out what a model takes, and
:mod:`anybatch.inputs` to look through ``type`` aliases.
"""

import inspect
import sys
from collections.abc import Mapping
from types import FunctionType, SimpleNamespace, UnionType
from typing import Annotated, Any, TypeAliasType, TypeVar, Union, get_args, get_origin, get_type_hints


class UnresolvedAnnotationError(Exception):
    """An annotation names something that does not exist at runtime."""


def resolve_alias(annotation: object) -> object:
    """Replace an alias made with ``type`` by what it stands for.

    Parameters
    ----------
    annotation : object
        Any type form.

    Returns
    -------
    object
        The type behind the alias, through any number of aliases; other types
        unchanged. Aliases nested in the type, as in ``list[Row]``, stay.

    Examples
    --------
    >>> type Batch[T] = list[T]
    >>> type Rows = Batch[str]
    >>> resolve_alias(Rows)
    list[str]
    """
    while True:
        origin = get_origin(annotation)
        if isinstance(annotation, TypeAliasType):
            annotation = annotation.__value__
        elif isinstance(origin, TypeAliasType):
            # Matched by name of the variable: the value may use the alias's
            # parameters in another order, or not at all.
            given = dict(zip(origin.__type_params__, get_args(annotation), strict=False))
            # Typed as Any by the standard library, which the subscript needs.
            value = origin.__value__
            used = getattr(value, "__parameters__", ())
            if isinstance(value, TypeVar):
                annotation = given.get(value, value)
            elif used:
                annotation = value[tuple(given.get(variable, variable) for variable in used)]
            else:
                annotation = value
        else:
            return annotation


def parameter_type(func: object, position: int) -> object:
    """Read the annotation of one parameter.

    The other annotations are not evaluated, so a return type imported only
    under ``TYPE_CHECKING`` does no harm.

    Parameters
    ----------
    func : object
        Function to inspect, as written in the class body.
    position : int
        Position of the parameter; 0 is ``self``.

    Returns
    -------
    object
        The type, with its aliases and ``Annotated`` marks. ``object`` when
        the signature says nothing: no annotation, ``Any``, a type variable,
        or no such positional parameter.

    Raises
    ------
    UnresolvedAnnotationError
        If the annotation is a string with a name that cannot be found.
    """
    func = inspect.unwrap(func) if callable(func) else func
    if not isinstance(func, FunctionType):
        return object
    names = func.__code__.co_varnames[: func.__code__.co_argcount]
    annotations = _raw_annotations(func)
    if position >= len(names) or names[position] not in annotations:
        return object
    name = names[position]
    holder = SimpleNamespace(__annotations__={name: annotations[name]})
    try:
        found: object = get_type_hints(holder, globalns=func.__globals__, include_extras=True)[name]
    except (NameError, AttributeError, SyntaxError, TypeError) as exc:
        raise UnresolvedAnnotationError(f"Cannot resolve the type of {name!r} in {func.__qualname__}: {exc}") from exc
    resolved = resolve_alias(found)
    return object if resolved is Any or isinstance(resolved, TypeVar) else found


def item_type(batch_type: object) -> object:
    """Find the type of one item of a batch.

    Parameters
    ----------
    batch_type : object
        Annotation of the batch, e.g. ``list[str]`` or ``Sequence[str]``.

    Returns
    -------
    object
        ``str`` for the examples; ``object`` if the annotation does not tell.
    """
    batch_type = resolve_alias(batch_type)
    origin, arguments = get_origin(batch_type), get_args(batch_type)
    if not (isinstance(origin, type) and issubclass(list, origin) and len(arguments) == 1):
        return object
    resolved = resolve_alias(arguments[0])
    return object if resolved is Any or isinstance(resolved, TypeVar) else arguments[0]


def union_members(annotation: object) -> tuple[object, ...]:
    """Split a union into its variants.

    Parameters
    ----------
    annotation : object
        Any type form.

    Returns
    -------
    tuple[object, ...]
        Variants of a union, with their own aliases and unions resolved; for
        any other type, the type itself.
    """
    resolved = resolve_alias(annotation)
    if get_origin(resolved) not in (Union, UnionType):
        return (resolved,)
    return tuple(member for variant in get_args(resolved) for member in union_members(variant))


def accepts(parameter: object, value: object) -> bool:
    """Tell whether a parameter can take values of a type.

    Meant for error messages about certain mistakes, not as a type checker:
    whatever cannot be decided at runtime counts as accepted.

    Parameters
    ----------
    parameter : object
        Annotation of the parameter.
    value : object
        Type of the values passed to it; ``object`` stands for unchecked
        values, which any parameter accepts.

    Returns
    -------
    bool
        ``False`` only if the types clearly contradict each other.

    Examples
    --------
    >>> accepts(float | None, int), accepts(list[float], list[str]), accepts(str, bytes)
    (True, False, False)
    """
    parameter, value = _bare(parameter), _bare(value)
    if parameter == value or parameter in (object, Any) or value in (object, Any):
        return True
    parameters, values = union_members(parameter), union_members(value)
    if len(parameters) > 1 or len(values) > 1:
        return all(any(accepts(wanted, given) for wanted in parameters) for given in values)
    wanted, given = get_origin(parameter) or parameter, get_origin(value) or value
    if not (isinstance(wanted, type) and isinstance(given, type)):
        return True
    # Type checkers let an int stand in for a float, though it is no subclass.
    if wanted is float and issubclass(given, int):
        return True
    try:
        if not issubclass(given, wanted):
            return False
    except TypeError:
        # Protocols and TypedDicts do not support the check.
        return True
    pairs = zip(get_args(parameter), get_args(value), strict=False)
    # Arguments of different classes need not correspond: dict[str, int] is an
    # Iterable[str].
    return wanted is not given or all(accepts(inner, item) for inner, item in pairs)


def _bare(annotation: object) -> object:
    """Remove aliases and ``Annotated`` marks around a type.

    Parameters
    ----------
    annotation : object
        Any type form.

    Returns
    -------
    object
        The type a checker would see.
    """
    annotation = resolve_alias(annotation)
    while get_origin(annotation) is Annotated:
        annotation = resolve_alias(get_args(annotation)[0])
    return annotation


def _raw_annotations(func: FunctionType) -> Mapping[str, object]:
    """Get annotations without failing on names that do not exist.

    Parameters
    ----------
    func : FunctionType
        Function to inspect.

    Returns
    -------
    Mapping[str, object]
        Types, strings, or forward references by parameter name.
    """
    if sys.version_info >= (3, 14):
        # Evaluated on access there, all at once: one unknown name would hide
        # the others.
        import annotationlib

        return annotationlib.get_annotations(func, format=annotationlib.Format.FORWARDREF)
    return func.__annotations__
