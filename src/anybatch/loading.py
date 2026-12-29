"""Find a model by name and create it from command-line options.

A model is a preset, ``easyocr``; a file or a folder with weights,
``yolo11n.pt``, whose contents choose the preset; or a class, ``path/to/file.py:ClassName`` or ``package.module:ClassName``.
The class may be left out when the module defines only one model. Importing a
module or weights runs their code, so the name must come from the operator, never from a client.
"""

import importlib
import importlib.util
import inspect
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, UnionType
from typing import TypeGuard, Union, cast, get_args, get_origin, get_type_hints

from pydantic import BaseModel, TypeAdapter, ValidationError

from anybatch.config import OPTION_PREFIX, Config, Given, explain
from anybatch.detection import detect_model
from anybatch.errors import AnyBatchError
from anybatch.inputs import describe_problems
from anybatch.model import InputT, Model, ParamsT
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
    preset : str | None
        Preset chosen for a file or a folder; ``None`` if the operator named
        the preset or the class.
    reason : str | None
        Why this preset was chosen.
    """

    factory: Callable[..., Model[object]]
    name: str
    options: Mapping[str, str] = field(default_factory=dict)
    preset: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class PresetChoice:
    """Preset that serves what the operator named.

    Attributes
    ----------
    preset : str
        Name of the preset.
    weights : str | None
        Weights that the name stands for; ``None`` if it names the preset.
    reason : str | None
        Why this preset was chosen for the weights.
    """

    preset: str
    weights: str | None = None
    reason: str | None = None


def resolve_model(spec: str) -> ModelTarget:
    """Find a preset or a model class.

    Parameters
    ----------
    spec : str
        Name of a preset, which always wins; a file or a folder with weights,
        whose contents choose the preset; a file that does not exist yet but
        whose suffix names the preset, such as ``yolo11n.pt``, which
        ultralytics downloads; or a class as :func:`find_model` takes it.

    Returns
    -------
    ModelTarget
        How to create the model.

    Raises
    ------
    AnyBatchError
        If there is no such model, it is not clear which preset serves the
        file, or the packages of the preset are missing.
    """
    chosen = choose_preset(spec)
    if chosen is None:
        cls = find_model(spec)
        return ModelTarget(cls, name=cls.__name__)
    if chosen.weights is None:
        return ModelTarget(PRESETS[chosen.preset].factory(), name=spec)
    path = Path(spec)
    return ModelTarget(
        PRESETS[chosen.preset].factory(),
        # resolve(), because "." has no name.
        name=path.resolve().name if path.is_dir() else path.stem,
        options={"weights": chosen.weights},
        preset=chosen.preset,
        reason=chosen.reason,
    )


def choose_preset(spec: str) -> PresetChoice | None:
    """Tell which preset serves a model, without importing it.

    Parameters
    ----------
    spec : str
        What to serve, as :func:`resolve_model` takes it.

    Returns
    -------
    PresetChoice | None
        The preset; ``None`` if `spec` has to be a model class.

    Raises
    ------
    AnyBatchError
        If it is not clear which preset serves the file.
    """  # noqa: DOC502  (raised while looking into the file)
    if spec in PRESETS:
        return PresetChoice(spec)
    path = Path(spec)
    # A folder may also be a Python package with a model class.
    is_folder = path.is_dir() and not (path / "__init__.py").is_file()
    if is_folder or (path.is_file() and path.suffix != ".py"):
        found = detect_model(path)
        return PresetChoice(found.preset, found.weights, found.reason)
    preset = PRESET_BY_SUFFIX.get(path.suffix)
    return None if preset is None else PresetChoice(preset, spec, f"the suffix is {path.suffix}")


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


def create_model(
    factory: Callable[..., Model[InputT, ParamsT]], options: Mapping[str, Given]
) -> Model[InputT, ParamsT]:
    """Create a model, checking its options by its type annotations.

    An argument whose type is a :class:`anybatch.Config` stands for its
    fields: each of them is an option.

    Parameters
    ----------
    factory : Callable[..., Model[InputT, ParamsT]]
        Model class or function that creates the model.
    options : Mapping[str, Given]
        Values by name. Text is converted: ``"ru,en"`` becomes two items for a
        ``list``, and JSON becomes a nested value.

    Returns
    -------
    Model[InputT, ParamsT]
        New model, not loaded.

    Raises
    ------
    ModelLoadError
        If an option is unknown, missing, or does not fit its type.
    """
    parameters = {
        name: parameter
        for name, parameter in inspect.signature(factory).parameters.items()
        if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    }
    annotated = factory.__init__ if isinstance(factory, type) else factory
    hints = get_type_hints(annotated) if parameters else {}
    configs = {name: hint for name, hint in hints.items() if name in parameters and _is_config(hint)}
    # Which options exist, and whether each must be given.
    required: dict[str, bool] = {}
    for name, parameter in parameters.items():
        has_default = parameter.default is not parameter.empty
        fields = {name: not has_default}
        if name in configs:
            fields = {key: item.is_required() and not has_default for key, item in configs[name].model_fields.items()}
        clash = required.keys() & fields.keys()
        if clash:
            raise ModelLoadError(f"Two arguments of the model have the option {', '.join(map(_flag, clash))}.")
        required |= fields
    known = ", ".join(_flag(name) for name in required) or "none"
    unknown = [
        given.label if given.label.startswith(OPTION_PREFIX) else _flag(name)
        for name, given in options.items()
        if name not in required
    ]
    if unknown:
        raise ModelLoadError(f"Unknown option {', '.join(unknown)}. Options of the model: {known}.")
    missing = [_flag(name) for name, is_required in required.items() if is_required and name not in options]
    if missing:
        raise ModelLoadError(f"The model needs {', '.join(missing)}.")
    arguments: dict[str, object] = {}
    for name, parameter in parameters.items():
        if name in configs:
            arguments[name] = _create_config(configs[name], options, parameter.default)
        elif name in options:
            arguments[name] = _convert(options[name], hints.get(name, str))
    return factory(**arguments)


def _is_config(hint: object) -> TypeGuard[type[Config]]:
    """Tell whether an argument takes a class of options.

    Parameters
    ----------
    hint : object
        Annotation of the argument.

    Returns
    -------
    TypeGuard[type[Config]]
        Whether it is a subclass of :class:`anybatch.Config`.
    """
    return isinstance(hint, type) and issubclass(hint, Config)


def _create_config(cls: type[Config], options: Mapping[str, Given], default: object) -> Config:
    """Fill a class of options.

    Parameters
    ----------
    cls : type[Config]
        The class.
    options : Mapping[str, Given]
        All options of the model.
    default : object
        Default of the argument. If it is an instance, its fields apply where
        no option is given.

    Returns
    -------
    Config
        Checked options.

    Raises
    ------
    ModelLoadError
        If they do not fit.
    """
    own = {name: options[name] for name in cls.model_fields if name in options}
    base = {name: getattr(default, name) for name in cls.model_fields} if isinstance(default, cls) else {}
    values = {name: from_text(given.value, cls.model_fields[name].annotation) for name, given in own.items()}
    try:
        return cls.model_validate({**base, **values}, by_name=True)
    except ValidationError as exc:
        raise ModelLoadError(explain(exc, own)) from exc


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
        unknown = ModelLoadError(
            f"No model {location!r}; give a file or a folder with weights, file.py:Class, package.module:Class, or a preset: {', '.join(PRESETS)}. "
            + "For weights on Hugging Face, name the preset: anybatch serve transformers --weights user/model."
        )
        if location.startswith(".") or "/" in location:
            # A path that does not exist; as a module, it would fail obscurely.
            raise unknown
        # The current directory, as `python -m` does.
        sys.path.insert(0, str(Path.cwd()))
        try:
            return importlib.import_module(location)
        except ModuleNotFoundError as exc:
            if exc.name and (location == exc.name or location.startswith(f"{exc.name}.")):
                raise unknown from exc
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


def _convert(given: Given, hint: object) -> object:
    """Convert an option to the type of its argument.

    Parameters
    ----------
    given : Given
        The option.
    hint : object
        Annotation of the argument.

    Returns
    -------
    object
        Converted value.

    Raises
    ------
    ModelLoadError
        If it does not fit.
    """
    try:
        return TypeAdapter(cast(type[object], hint)).validate_python(from_text(given.value, hint))
    except ValidationError as exc:
        raise ModelLoadError(f"{given.label}: {describe_problems(exc)}") from exc


def from_text(value: object, hint: object) -> object:
    """Read text from a command line or a variable as the structure it stands for.

    Parameters
    ----------
    value : object
        Text, or a typed value from YAML, which stays as it is.
    hint : object
        Type it has to fit.

    Returns
    -------
    object
        Parsed JSON for a nested type, the parts between commas for a list,
        otherwise `value`.
    """
    if not isinstance(value, str):
        return value
    variants = get_args(hint) if get_origin(hint) in (Union, UnionType) else (hint,)
    kinds = [get_origin(variant) or variant for variant in variants]
    is_list = any(kind in (list, tuple, set, Sequence) for kind in kinds)
    is_nested = any(
        kind in (dict, Mapping) or (isinstance(kind, type) and issubclass(kind, BaseModel)) for kind in kinds
    )
    if (is_list and value.lstrip().startswith("[")) or is_nested:
        try:
            return cast(object, json.loads(value))
        except ValueError:
            return value
    return [part.strip() for part in value.split(",")] if is_list else value
