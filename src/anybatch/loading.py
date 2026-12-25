"""Find a model by name and create it from command-line options.

A model is a preset, ``easyocr``; a file, ``yolo11n.pt`` or ``model.joblib``;
or a class, ``path/to/file.py:ClassName`` or ``package.module:ClassName``.
The class may be left out when the module defines only one model. Importing a
module or weights runs their code, so the name must come from the operator, never from a client.
"""

import importlib
import importlib.util
import inspect
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, UnionType
from typing import Union, cast, get_args, get_origin, get_type_hints

from pydantic import TypeAdapter, ValidationError

from anybatch.errors import AnyBatchError
from anybatch.inputs import describe_problems
from anybatch.model import Model
from anybatch.presets import PRESET_BY_SUFFIX, PRESETS


class ModelLoadError(AnyBatchError):
    """The model cannot be found or its options are wrong."""


@dataclass(frozen=True, slots=True)
class ModelTarget:
    """What a name on the command line stands for.

    Attributes
    ----------
    factory : Callable[..., Model[object]]
        Model class or function that creates the model.
    name : str
        Default name in the API.
    options : Mapping[str, str]
        Options implied by the name, such as the weights.
    """

    factory: Callable[..., Model[object]]
    name: str
    options: Mapping[str, str] = field(default_factory=dict)


def resolve_model(spec: str) -> ModelTarget:
    """Find a preset or a model class.

    Parameters
    ----------
    spec : str
        Name of a preset, a file with weights whose suffix names the preset,
        such as ``.pt`` for ``yolo``, or a class
        as :func:`find_model` takes it.

    Returns
    -------
    ModelTarget
        How to create the model.

    Raises
    ------
    AnyBatchError
        If there is no such model, or the packages of the preset are missing.
    """
    if spec in PRESETS:
        return ModelTarget(PRESETS[spec].factory(), name=spec)
    preset = PRESET_BY_SUFFIX.get(Path(spec).suffix)
    if preset is not None:
        return ModelTarget(PRESETS[preset].factory(), name=Path(spec).stem, options={"weights": spec})
    cls = find_model(spec)
    return ModelTarget(cls, name=cls.__name__)


def find_model(spec: str) -> type[Model[object]]:
    """Import a model class.

    Parameters
    ----------
    spec : str
        ``file.py:Class``, ``package.module:Class``, or either without the
        class.

    Returns
    -------
    type[Model[object]]
        The class, not instantiated.

    Raises
    ------
    ModelLoadError
        If the module or the class does not exist, or the choice is ambiguous.
    """
    location, separator, class_name = spec.rpartition(":")
    if not separator:
        location, class_name = spec, ""
    module = _import_module(location)
    if class_name:
        found: object = getattr(module, class_name, None)
        if not (isinstance(found, type) and issubclass(found, Model)):
            raise ModelLoadError(f"{location} has no model class {class_name!r}; it defines: {_names(module)}.")
        return found
    models = _models_in(module)
    if len(models) != 1:
        raise ModelLoadError(f"Name the class, e.g. {location}:MyModel; {location} defines: {_names(module)}.")
    return models[0]


def create_model(factory: Callable[..., Model[object]], options: Mapping[str, str]) -> Model[object]:
    """Create a model, converting text options by its type annotations.

    Parameters
    ----------
    factory : Callable[..., Model[object]]
        Model class or function that creates the model.
    options : Mapping[str, str]
        Text by argument name. ``"ru,en"`` becomes two items for a ``list``.

    Returns
    -------
    Model[object]
        New model, not loaded.

    Raises
    ------
    ModelLoadError
        If an option is unknown, missing, or does not fit its type.
    """
    accepted = {
        name: parameter
        for name, parameter in inspect.signature(factory).parameters.items()
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    }
    known = ", ".join(_flag(name) for name in accepted) or "none"
    unknown = [_flag(name) for name in options if name not in accepted]
    if unknown:
        raise ModelLoadError(f"Unknown option {', '.join(unknown)}. Options of the model: {known}.")
    missing = [
        _flag(name)
        for name, parameter in accepted.items()
        if parameter.default is parameter.empty and name not in options
    ]
    if missing:
        raise ModelLoadError(f"The model needs {', '.join(missing)}.")
    annotated = factory.__init__ if isinstance(factory, type) else factory
    hints = get_type_hints(annotated) if accepted else {}
    return factory(**{name: _convert(name, text, hints.get(name, str)) for name, text in options.items()})


def parse_options(arguments: Sequence[str]) -> dict[str, str]:
    """Read ``--name value`` pairs that belong to the model.

    Parameters
    ----------
    arguments : Sequence[str]
        Command-line arguments the server does not know.

    Returns
    -------
    dict[str, str]
        Text by argument name. A flag without a value means ``"true"``, and
        ``--no-name`` means ``"false"`` for ``name``.

    Raises
    ------
    ModelLoadError
        If an argument does not start with ``--``.

    Examples
    --------
    >>> parse_options(["--langs", "ru,en", "--half", "--no-warmup", "--score=0.5"])
    {'langs': 'ru,en', 'half': 'true', 'warmup': 'false', 'score': '0.5'}
    """
    options: dict[str, str] = {}
    remaining = list(arguments)
    while remaining:
        argument = remaining.pop(0)
        if not argument.startswith("--"):
            raise ModelLoadError(f"Unexpected argument {argument!r}; model options look like --name value.")
        name, has_value, value = argument[2:].partition("=")
        if not has_value:
            if remaining and not remaining[0].startswith("--"):
                value = remaining.pop(0)
            elif name.startswith("no-"):
                name, value = name.removeprefix("no-"), "false"
            else:
                value = "true"
        options[name.replace("-", "_")] = value
    return options


def _import_module(location: str) -> ModuleType:
    """Import a file or an installed module.

    Parameters
    ----------
    location : str
        Path ending in ``.py``, or a dotted module name.

    Returns
    -------
    ModuleType
        The module.

    Raises
    ------
    ModelLoadError
        If it does not exist. Errors inside the module pass through.
    """
    if not location.endswith(".py"):
        # The current directory, as `python -m` does.
        sys.path.insert(0, str(Path.cwd()))
        try:
            return importlib.import_module(location)
        except ModuleNotFoundError as exc:
            if exc.name and (location == exc.name or location.startswith(f"{exc.name}.")):
                raise ModelLoadError(
                    f"No model {location!r}; give file.py:Class, package.module:Class, a .pt, .onnx, or .joblib file, or a preset: {', '.join(PRESETS)}."
                ) from exc
            raise
    path = Path(location).resolve()
    module_spec = importlib.util.spec_from_file_location(path.stem, path)
    if not path.is_file() or module_spec is None or module_spec.loader is None:
        raise ModelLoadError(f"There is no file {path}.")
    # Lets the file import its neighbors, as if it were run as a script.
    sys.path.insert(0, str(path.parent))
    module = importlib.util.module_from_spec(module_spec)
    # Registered first: dataclasses and pydantic look the module up by name.
    sys.modules[path.stem] = module
    module_spec.loader.exec_module(module)
    return module


def _models_in(module: ModuleType) -> list[type[Model[object]]]:
    """List the model classes a module defines itself.

    Parameters
    ----------
    module : ModuleType
        Module to search.

    Returns
    -------
    list[type[Model[object]]]
        Classes in definition order, without imported ones.
    """
    return [
        value
        for value in vars(module).values()
        if isinstance(value, type) and issubclass(value, Model) and value.__module__ == module.__name__
    ]


def _names(module: ModuleType) -> str:
    """List model names for an error message.

    Parameters
    ----------
    module : ModuleType
        Module to search.

    Returns
    -------
    str
        Comma-separated names, or ``"no models"``.
    """
    return ", ".join(cls.__name__ for cls in _models_in(module)) or "no models"


def _flag(name: str) -> str:
    """Write an argument name as a command-line option.

    Parameters
    ----------
    name : str
        Python name.

    Returns
    -------
    str
        For example ``"--max-side"``.
    """
    return f"--{name.replace('_', '-')}"


def _convert(name: str, text: str, hint: object) -> object:
    """Convert the text of an option to the type of its argument.

    Parameters
    ----------
    name : str
        Argument name, for the error message.
    text : str
        Text from the command line.
    hint : object
        Annotation of the argument.

    Returns
    -------
    object
        Converted value.

    Raises
    ------
    ModelLoadError
        If the text does not fit.
    """
    variants = get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)
    is_list = any((get_origin(variant) or variant) in (list, tuple, set, Sequence) for variant in variants)
    value = [part.strip() for part in text.split(",")] if is_list else text
    try:
        return TypeAdapter(cast(type[object], hint)).validate_python(value)
    except ValidationError as exc:
        raise ModelLoadError(f"{_flag(name)} {text}: {describe_problems(exc)}") from exc
