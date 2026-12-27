"""Settings of a server from the command line, the environment, YAML, and code.

Whoever runs a server can override whoever wrote it, without a new build::

    code  <  YAML file  <  ANYBATCH_* variables  <  command line

A setting has one name everywhere: ``--max-pending``, ``ANYBATCH_MAX_PENDING``,
``max_pending`` in YAML and in Python. Options of the model are kept apart, so
that they cannot collide with it: ``ANYBATCH_MODEL_WEIGHTS``, or ``weights``
under ``options`` in YAML.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from os import PathLike
from pathlib import Path
from typing import ClassVar, Literal, TypedDict, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from anybatch.batcher import BatchConfig
from anybatch.errors import AnyBatchError
from anybatch.model import InputT, Model, ParamsT
from anybatch.server.logs import LogFormat, LogLevel

PREFIX = "ANYBATCH_"
OPTION_PREFIX = "ANYBATCH_MODEL_"

_LIMITS = ("max_batch_size", "max_wait_ms")
_KEYS = ("api_key", "api_keys_file")
# Kubernetes describes every service of a namespace in the variables of its
# pods. For a service named "anybatch" that is ANYBATCH_PORT=tcp://10.0.0.1:80,
# ANYBATCH_SERVICE_HOST and others, which are not meant for us.
_KUBERNETES_NAME = re.compile(r"_SERVICE_HOST$|_SERVICE_PORT(_|$)|_PORT_\d+_(TCP|UDP|SCTP)(_|$)")
_KUBERNETES_PORT = re.compile(r"(tcp|udp|sctp)://")


class ConfigError(AnyBatchError, ValueError):
    """A setting is unknown or wrong; the message says where it was given."""


class Config(BaseModel):
    """Options of a model, given once when the server starts.

    Subclass it, declare the fields, and take it in ``__init__``. Each field
    can then be set as an option of the command line, a variable
    ``ANYBATCH_MODEL_<FIELD>``, or a key under ``options`` in YAML, and is
    checked before the model loads. Not to be confused with
    :class:`anybatch.Params`, which clients send with every request.

    Attributes
    ----------
    model_config : ConfigDict
        Pydantic settings shared by all option classes.

    Examples
    --------
    >>> class OcrConfig(Config):
    ...     langs: list[str] = ["en"]
    ...     min_score: float = Field(default=0.3, ge=0, le=1)
    >>> class Ocr(Model):
    ...     task = "ocr"
    ...
    ...     def __init__(self, config: OcrConfig) -> None:
    ...         self.config = config
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class AppOptions(TypedDict, total=False):
    """Settings of the HTTP API, for :func:`anybatch.create_app`.

    Attributes
    ----------
    config : str | PathLike[str]
        YAML file with settings.
    served_model_name : str
        Name in the API. By default the name of the class.
    api_key : str
        Key that requests to ``/v1`` must carry. Without one the API is open.
    api_keys_file : str | PathLike[str]
        Instead of `api_key`: a file with a ``name: key`` line for every
        client. Edits apply without a restart.
    max_batch_size : int | Mapping[str, int]
        Replaces the limit in ``@batched``, for all stages or by stage.
    max_wait_ms : float | Mapping[str, float]
        The same for the wait of an idle model.
    max_pending : int
        Unfinished inputs before answering 429.
    timeout : float
        Seconds before answering 504.
    max_decoded : int
        Most decoded inputs in memory.
    max_body_mb : int
        Larger requests are rejected with 413.
    cpu_workers : int
        Threads for decoding and ``Model.offload``. By default one per core.
    prepare_ahead : bool
        Whether to prepare the next batch while the GPU computes the current
        one. By default only for the presets ``yolo`` and ``timm``; true also
        turns it on for those of texts.
    jobs_dir : str | PathLike[str]
        Accept background jobs and keep them in this directory, inputs of
        clients included.
    jobs_redis_url : str
        Instead of `jobs_dir`: keep background jobs in this Redis, for
        example ``redis://localhost:6379/0``. All servers with the same model
        name share them. Needs the extra ``redis``.
    jobs_ttl_hours : float
        How long to keep a finished job.
    jobs_max_mb : int
        Inputs of unfinished jobs before answering 429.
    jobs_concurrency : int
        Inputs of jobs computed at a time. By default two full batches.
    jobs_rpm : float
        Inputs of jobs started per minute, evenly. By default no limit.
    access_log_sample : float
        Share of successful requests to log, from 0 to 1. Failed and slow
        requests are always logged.
    slow_request_ms : float
        Requests at least this long count as slow.
    docs : bool
        Whether to serve the documentation at ``/docs`` and ``/redoc``, its
        source ``/openapi.json``, and ``/playground``, which is built from the
        same document. If false, `playground` has no effect.
    playground : bool
        Whether to serve the page for trying the model at ``/playground``.
    playground_examples : str | PathLike[str]
        Directory with inputs to offer on that page: images, or ``.txt`` and
        ``.json`` files with one input each. Its files are readable without
        an API key.
    otlp_traces_endpoint : str
        Send a trace of each request to this OpenTelemetry collector, for
        example ``http://localhost:4318/v1/traces``. Needs the extra ``otel``.
    """

    config: str | PathLike[str]
    served_model_name: str
    api_key: str
    api_keys_file: str | PathLike[str]
    max_batch_size: int | Mapping[str, int]
    max_wait_ms: float | Mapping[str, float]
    max_pending: int
    timeout: float
    max_decoded: int
    max_body_mb: int
    cpu_workers: int
    prepare_ahead: bool
    jobs_dir: str | PathLike[str]
    jobs_redis_url: str
    jobs_ttl_hours: float
    jobs_max_mb: int
    jobs_concurrency: int
    jobs_rpm: float
    access_log_sample: float
    slow_request_ms: float
    docs: bool
    playground: bool
    playground_examples: str | PathLike[str]
    otlp_traces_endpoint: str


class ServeOptions(AppOptions, total=False):
    """Settings for :func:`anybatch.serve`: those of the API and of the process.

    Attributes
    ----------
    host : str
        Address to listen on; ``"0.0.0.0"`` for all. By default only this
        machine can connect.
    port : int
        Port to listen on, 8000 by default.
    engine : Literal["thread", "process"]
        Where batches form and the model runs: in the process that answers
        HTTP, or in one of its own. By default ``"thread"``, and ``"process"``
        with several API servers, which cannot do without.
    api_server_count : int
        Processes that answer HTTP, 1 by default. All use the same model.
    log_level : Literal["debug", "info", "warning", "error"]
        Least severe level to log. ``"debug"`` adds a line for every batch and
        the messages of exceptions, which may quote a client's input.
    log_format : Literal["console", "json"]
        ``"console"`` for people, the default, or ``"json"`` for programs that
        collect logs.
    """

    host: str
    port: int
    engine: Literal["thread", "process"]
    api_server_count: int
    log_level: Literal["debug", "info", "warning", "error"]
    log_format: Literal["console", "json"]


class EngineMode(StrEnum):
    """Where the engine runs."""

    THREAD = "thread"
    PROCESS = "process"


class ServerConfig(BaseModel):
    """Checked settings with their defaults; :class:`ServeOptions` describes them.

    Limits of stages are not here, because checking them takes the model; see
    :func:`batch_configs`.

    Attributes
    ----------
    model_config : ConfigDict
        Pydantic settings.
    model : str | None
        What to serve, as ``anybatch serve`` takes it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    model: str | None = None
    served_model_name: str | None = None
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=0, le=65535)
    engine: EngineMode | None = None
    api_server_count: int = Field(default=1, ge=1)
    api_key: str | None = None
    api_keys_file: Path | None = None
    max_pending: int = Field(default=256, ge=1)
    timeout: float = Field(default=60.0, gt=0)
    max_decoded: int | None = Field(default=None, ge=1)
    max_body_mb: int = Field(default=64, ge=1)
    cpu_workers: int | None = Field(default=None, ge=1)
    prepare_ahead: bool | None = None
    jobs_dir: Path | None = None
    jobs_redis_url: str | None = None
    jobs_ttl_hours: float = Field(default=24.0, ge=0)
    jobs_max_mb: int = Field(default=10240, ge=1)
    jobs_concurrency: int | None = Field(default=None, ge=1)
    jobs_rpm: float | None = Field(default=None, gt=0)
    log_level: LogLevel = LogLevel.INFO
    log_format: LogFormat = LogFormat.CONSOLE
    access_log_sample: float = Field(default=0.01, ge=0, le=1)
    slow_request_ms: float = Field(default=1000, ge=0)
    docs: bool = True
    playground: bool = True
    playground_examples: Path | None = None
    otlp_traces_endpoint: str | None = None


@dataclass(frozen=True, slots=True)
class Given:
    """A value as somebody wrote it.

    Attributes
    ----------
    value : object
        Text, or a typed value from YAML or code.
    label : str
        Where it was given, for error messages, such as ``ANYBATCH_PORT``.
        Never contains the value of a variable, which may be a secret.
    """

    value: object
    label: str


@dataclass(frozen=True, slots=True)
class Source:
    """Everything one place says, by name.

    Attributes
    ----------
    settings : Mapping[str, Given]
        Settings of the server.
    options : Mapping[str, Given]
        Options of the model.
    """

    settings: Mapping[str, Given] = field(default_factory=dict)
    options: Mapping[str, Given] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Settings:
    """Settings of all sources put together.

    Attributes
    ----------
    server : ServerConfig
        Settings of the server.
    sources : Sequence[Source]
        The sources, the strongest last.
    environment : Sequence[str]
        Names of the variables that were used.
    unknown_environment : Sequence[str]
        Variables that look like settings but are none.
    """

    server: ServerConfig
    sources: Sequence[Source]
    environment: Sequence[str]
    unknown_environment: Sequence[str]

    def model_options(self, implied: Mapping[str, str] | None = None) -> dict[str, Given]:
        """Collect the options of the model.

        Parameters
        ----------
        implied : Mapping[str, str] | None
            Options that follow from the name of the model, such as the
            weights for ``best.pt``. They are as strong as that name.

        Returns
        -------
        dict[str, Given]
            The strongest value of each option.
        """
        named_by = max((index for index, source in enumerate(self.sources) if "model" in source.settings), default=0)
        options: dict[str, Given] = {}
        for index, source in enumerate(self.sources):
            if index == named_by:
                options |= {name: Given(value, f"--{name} {value}") for name, value in (implied or {}).items()}
            options |= source.options
        return options


def load_settings(
    code: Mapping[str, object],
    environment: Mapping[str, str],
    flags: Mapping[str, object] | None = None,
    flag_options: Mapping[str, str] | None = None,
) -> Settings:
    """Read all sources and check the settings of the server.

    Parameters
    ----------
    code : Mapping[str, object]
        Arguments of ``ab.serve`` or ``ab.create_app``.
    environment : Mapping[str, str]
        Variables of the process.
    flags : Mapping[str, object] | None
        Options given on the command line, without defaults.
    flag_options : Mapping[str, str] | None
        Options of the model given on the command line.

    Returns
    -------
    Settings
        Checked settings. Options of the model and limits of stages are
        checked later, against the model.

    Raises
    ------
    ConfigError
        If a setting is unknown or wrong, or the YAML file cannot be read.
    """
    in_code = Source({name: Given(value, name) for name, value in code.items() if value is not None})
    in_environment, unknown = _read_environment(environment)
    on_command_line = Source(
        {name: Given(value, _flag(name)) for name, value in (flags or {}).items()},
        {name: Given(value, f"{_flag(name)} {value}") for name, value in (flag_options or {}).items()},
    )
    merged: dict[str, Given] = {}
    for source in (in_code, in_environment, on_command_line):
        merged |= source.settings
    path = merged.get("config")
    in_file = Source() if path is None else read_file(Path(str(path.value)))
    sources = (in_code, in_file, in_environment, on_command_line)
    merged = {}
    for source in sources:
        merged |= source.settings
    plain = {name: given for name, given in merged.items() if name not in ("config", *_LIMITS)}
    try:
        server = ServerConfig.model_validate({name: given.value for name, given in plain.items()})
    except ValidationError as exc:
        raise ConfigError(explain(exc, plain)) from exc
    names = [given.label for part in (in_environment.settings, in_environment.options) for given in part.values()]
    return Settings(server, sources, sorted(names), unknown)


def explain(error: ValidationError, given: Mapping[str, Given]) -> str:
    """Say what is wrong and where it was written, without the value.

    Parameters
    ----------
    error : ValidationError
        Error of a model whose fields are the names in `given`.
    given : Mapping[str, Given]
        The values that were checked.

    Returns
    -------
    str
        For example ``"ANYBATCH_PORT: Input should be a valid integer"``.
    """
    problems: list[str] = []
    for item in error.errors(include_input=False, include_url=False):
        first, *rest = [str(part) for part in item["loc"]] or [""]
        place = ".".join([given[first].label if first in given else first, *rest])
        problems.append(f"{place}: {item['msg']}" if place else item["msg"])
    return "; ".join(problems)


def read_file(path: Path) -> Source:
    """Read settings from a YAML file.

    Parameters
    ----------
    path : Path
        The file. Relative paths inside it start at the working directory, as
        they do on the command line.

    Returns
    -------
    Source
        Its content. A key without a value counts as not given.

    Raises
    ------
    ConfigError
        If it cannot be read, is not a mapping, or has an unknown key, an API
        key, or a password: configuration files end up in repositories and
        images.
    """
    import yaml

    try:
        content: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"Cannot read the config {path}: {type(exc).__name__}.") from exc
    except yaml.YAMLError as exc:
        # The full message quotes the file.
        mark = getattr(exc, "problem_mark", None)
        line = "" if mark is None else f", line {mark.line + 1}"
        raise ConfigError(f"{path}{line}: this is not valid YAML.") from exc
    values = _mapping(content, str(path))
    options = _mapping(values.pop("options", None), f"options in {path}")
    stages = _mapping(values.pop("stages", None), f"stages in {path}")
    if "api_key" in values:
        raise ConfigError(f"{path}: api_key does not belong in a file; use ANYBATCH_API_KEY or api_keys_file.")
    if "@" in str(values.get("jobs_redis_url")):
        raise ConfigError(f"{path}: a password does not belong in a file; use ANYBATCH_JOBS_REDIS_URL.")
    known = [name for name in (*ServerConfig.model_fields, *_LIMITS) if name != "api_key"]
    unknown = [name for name in values if name not in known]
    if unknown:
        raise ConfigError(
            f"{path}: unknown settings {', '.join(unknown)}. Options of the model go under options; "
            + f"settings: {', '.join([*known, 'stages', 'options'])}."
        )
    settings = {name: Given(value, f"{name} in {path}") for name, value in values.items()}
    by_limit: dict[str, dict[str, object]] = {limit: {} for limit in _LIMITS}
    for stage, limits in stages.items():
        for limit, value in _mapping(limits, f"stages.{stage} in {path}").items():
            if limit not in by_limit:
                raise ConfigError(f"stages.{stage} in {path}: unknown limit {limit}; use {' or '.join(_LIMITS)}.")
            by_limit[limit][stage] = value
    for limit, by_stage in by_limit.items():
        if by_stage and limit in settings:
            # stages wins over max_batch_size and max_wait_ms next to it.
            by_stage = dict(_by_stage(settings[limit].value)) | by_stage
        if by_stage:
            settings[limit] = Given(by_stage, f"{limit} in {path}")
    return Source(settings, {name: Given(value, f"options.{name} in {path}") for name, value in options.items()})


def batch_configs(model: Model[InputT, ParamsT], sources: Sequence[Source]) -> dict[str, BatchConfig]:
    """Combine the limits of all sources with those of the model.

    Within a source a limit for one stage beats the one for all; a stronger
    source beats both.

    Parameters
    ----------
    model : Model[InputT, ParamsT]
        Model whose stages to configure.
    sources : Sequence[Source]
        The sources, the strongest last.

    Returns
    -------
    dict[str, BatchConfig]
        Limits of every stage.

    Raises
    ------
    ConfigError
        If a value is malformed or names a stage the model does not have.
    """
    stages = model.stages()
    limits: dict[str, dict[str, float]] = {
        "max_batch_size": {name: stage.config.max_batch_size for name, stage in stages.items()},
        "max_wait_ms": {name: stage.config.max_wait_ms for name, stage in stages.items()},
    }
    labels: list[str] = []
    for source in sources:
        for limit, by_stage in limits.items():
            given = source.settings.get(limit)
            if given is None:
                continue
            labels.append(given.label)
            # The general value first, so that the order does not matter.
            for stage, value in sorted(_by_stage(given.value), key=lambda item: item[0] != ""):
                if stage and stage not in stages:
                    raise ConfigError(f"{given.label}: no stage {stage!r}; the model has stages {', '.join(stages)}.")
                number = _number(value, is_whole=limit == "max_batch_size")
                if number is None:
                    raise ConfigError(f"{given.label}: expected a number or STAGE=number.")
                by_stage.update(dict.fromkeys([stage] if stage else stages, number))
    try:
        return {name: BatchConfig(int(limits["max_batch_size"][name]), limits["max_wait_ms"][name]) for name in stages}
    except ValueError as exc:
        raise ConfigError(f"{', '.join(labels)}: {exc}" if labels else str(exc)) from exc


def _by_stage(value: object) -> list[tuple[str, object]]:
    """Split a limit by stages.

    Parameters
    ----------
    value : object
        A number, a mapping, text such as ``"detect=4 recognize=64"``, or a
        list of such texts.

    Returns
    -------
    list[tuple[str, object]]
        Stage and limit; the stage is empty for a limit of all stages.

    Examples
    --------
    >>> _by_stage("8 recognize=64"), _by_stage({"detect": 4}), _by_stage(8)
    ([('', '8'), ('recognize', '64')], [('detect', 4)], [('', 8)])
    """
    if isinstance(value, Mapping):
        return [(str(stage), limit) for stage, limit in value.items()]
    if isinstance(value, list | tuple):
        return [pair for item in value for pair in _by_stage(item)]
    if isinstance(value, str):
        pairs = [part.rpartition("=") for part in value.replace(",", " ").split()]
        return [(stage, limit) for stage, _, limit in pairs]
    return [("", value)]


def _number(value: object, *, is_whole: bool) -> float | None:
    """Read a limit.

    Parameters
    ----------
    value : object
        Number or text.
    is_whole : bool
        Whether fractions are wrong.

    Returns
    -------
    float | None
        The number, or ``None`` if it is not one.
    """
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return None if is_whole and not number.is_integer() else number


def _read_environment(environment: Mapping[str, str]) -> tuple[Source, list[str]]:
    """Pick the settings out of the variables of the process.

    Parameters
    ----------
    environment : Mapping[str, str]
        All variables.

    Returns
    -------
    tuple[Source, list[str]]
        Settings, and names that start like one but are unknown. An empty
        value counts as not given, because Compose files produce those with
        ``${NAME:-}``. API keys are the exception: treating an empty one as
        absent would open the API.
    """
    settings: dict[str, Given] = {}
    options: dict[str, Given] = {}
    unknown: list[str] = []
    known = {"config", *ServerConfig.model_fields, *_LIMITS}
    for variable, value in environment.items():
        if not variable.startswith(PREFIX) or _KUBERNETES_NAME.search(variable):
            continue
        if variable.endswith("_PORT") and _KUBERNETES_PORT.match(value):
            continue
        name = variable.removeprefix(PREFIX).lower()
        if not value and name not in _KEYS:
            continue
        if name in known:
            settings[name] = Given(value, variable)
        elif variable.startswith(OPTION_PREFIX):
            options[variable.removeprefix(OPTION_PREFIX).lower()] = Given(value, variable)
        else:
            unknown.append(variable)
    return Source(settings, options), sorted(unknown)


def _mapping(value: object, place: str) -> dict[str, object]:
    """Check that a part of a YAML file is a mapping.

    Parameters
    ----------
    value : object
        Parsed YAML.
    place : str
        What it is, for the error message.

    Returns
    -------
    dict[str, object]
        The entries that have a value; none if the part is empty.

    Raises
    ------
    ConfigError
        If it is something else, or a key is not text.
    """
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ConfigError(f"{place}: expected lines of the form 'name: value'.")
    return {name: item for name, item in cast(dict[str, object], value).items() if item is not None}


def _flag(name: str) -> str:
    """Write a name as an option of the command line.

    Parameters
    ----------
    name : str
        Python name.

    Returns
    -------
    str
        For example ``"--max-pending"``.
    """
    return f"--{name.replace('_', '-')}"
