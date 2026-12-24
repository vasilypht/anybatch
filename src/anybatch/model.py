"""The API for writing models: :class:`Model` and :func:`batched`.

A model is written as if it served one request at a time. The only methods
that see batches are the ones marked with :func:`batched`; the engine gathers
their items from all requests in flight::

    run(image A) ── await self.detect(A) ──┐
    run(image B) ── await self.detect(B) ──┼──> detect([A, B, C])
    run(image C) ── await self.detect(C) ──┘

There are two levels, and the second only adds to the first:

1. One stage. Write ``load`` and a batched ``forward``.
2. Any flow. Also write ``run``: call stages in any order, several times, or
   in parallel, and move CPU work off the event loop with ``self.offload``.

This module does not import a model runtime. PyTorch, ONNX Runtime,
scikit-learn, or plain Python all look the same from here.
"""

import inspect
import re
from collections.abc import Callable, Hashable, Iterable, Mapping
from types import get_original_bases
from typing import ClassVar, ForwardRef, Generic, Protocol, Self, cast, get_args, get_origin, overload

from pydantic import BaseModel, ConfigDict
from typing_extensions import TypeVar

from anybatch.batcher import BatchConfig, Batcher
from anybatch.context import current_request

_DEFAULT_STAGE = "forward"
_TASK_PATTERN = re.compile(r"[a-z][a-z0-9_-]*")
# Written into the instance by the engine rather than in Model.__init__, so
# that a subclass may define __init__ without calling super().
_RUNTIME_ATTRIBUTE = "_anybatch_runtime"


class Params(BaseModel):
    """Request parameters of a model, such as a confidence threshold.

    Subclass it and declare the fields. Unknown names are rejected, so a typo
    in a request is an error rather than a silently ignored setting.

    Attributes
    ----------
    model_config : ConfigDict
        Pydantic settings shared by all parameter classes.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)


InputT = TypeVar("InputT", default=object)
ParamsT = TypeVar("ParamsT", bound=Params, default=Params)


class ModelRuntime(Protocol):
    """What the engine provides to a model it runs."""

    def batcher(self, stage: str) -> Batcher[object, object]:
        """Return the batcher of a stage.

        Parameters
        ----------
        stage : str
            Name of a batched method.

        Returns
        -------
        Batcher[object, object]
            Running batcher.
        """
        ...

    async def offload[T](self, func: Callable[[], T]) -> T:
        """Run a function in the CPU thread pool.

        Parameters
        ----------
        func : Callable[[], T]
            Function to run.

        Returns
        -------
        T
            Its result.
        """
        ...


class Stage[In, Out]:
    """A batched method bound to a model: ``self.detect``.

    Parameters
    ----------
    name : str
        Name of the method.
    call : Callable[[list[In]], Iterable[Out]]
        The method as written, taking a whole batch.
    runtime : ModelRuntime | None
        Runtime of the engine that runs the model; ``None`` outside an engine.
    """

    def __init__(self, name: str, call: Callable[[list[In]], Iterable[Out]], runtime: ModelRuntime | None) -> None:
        self._name: str = name
        self._call: Callable[[list[In]], Iterable[Out]] = call
        self._runtime: ModelRuntime | None = runtime

    async def __call__(self, item: In) -> Out:
        """Run one item, batched with items of other requests.

        Parameters
        ----------
        item : In
            Input of the stage, not a list.

        Returns
        -------
        Out
            The output for `item`.
        """
        return (await self.map([item]))[0]

    async def map(self, items: Iterable[In]) -> list[Out]:
        """Run several items of this request, e.g. the text lines of a page.

        Items may land in different batches and share them with other requests.

        Parameters
        ----------
        items : Iterable[In]
            Inputs of the stage; may be empty.

        Returns
        -------
        list[Out]
            Outputs in the order of `items`.

        Raises
        ------
        RuntimeError
            If the model is not run by an engine.
        """
        request = current_request.get()
        if self._runtime is None or request is None:
            raise RuntimeError(
                f"Stage {self._name!r} was awaited outside an engine. Run the model with anybatch.Engine, "
                + f"or call {self._name}.direct([...]) to run a batch without batching across requests."
            )
        # The runtime stores the batchers of all stages without their item
        # types; this one was built from the same method as this Stage.
        batcher = cast(Batcher[In, Out], self._runtime.batcher(self._name))
        return await batcher.map(items, request)

    def direct(self, batch: list[In]) -> list[Out]:
        """Call the method on a ready batch, in the current thread.

        For warm-up in ``load`` and for tests; it needs no engine.

        Parameters
        ----------
        batch : list[In]
            Items to run together.

        Returns
        -------
        list[Out]
            What the method returned.
        """
        return list(self._call(batch))


class BatchedMethod[In, Out]:
    """Descriptor behind :func:`batched`; accessing it gives a :class:`Stage`.

    Parameters
    ----------
    func : Callable[[object, list[In]], Iterable[Out]]
        The decorated method.
    config : BatchConfig
        Default batch limits; the engine can override them.
    key : Callable[[In], Hashable] | None
        Grouping key; see :func:`batched`.

    Attributes
    ----------
    config : BatchConfig
        Default batch limits.
    key : Callable[[In], Hashable] | None
        Grouping key.
    """

    def __init__(
        self,
        func: Callable[[object, list[In]], Iterable[Out]],
        config: BatchConfig,
        key: Callable[[In], Hashable] | None,
    ) -> None:
        self._func: Callable[[object, list[In]], Iterable[Out]] = func
        self._name: str = getattr(func, "__name__", "stage")
        self.config: BatchConfig = config
        self.key: Callable[[In], Hashable] | None = key
        self.__doc__: str | None = func.__doc__

    def __set_name__(self, owner: type, name: str) -> None:
        """Remember the attribute name, which is also the stage name.

        Parameters
        ----------
        owner : type
            Class being defined.
        name : str
            Attribute the method is assigned to.
        """
        self._name = name

    @overload
    def __get__(self, instance: None, owner: type) -> Self: ...

    @overload
    def __get__(self, instance: object, owner: type) -> Stage[In, Out]: ...

    def __get__(self, instance: object | None, owner: type) -> Self | Stage[In, Out]:
        """Bind the method to a model.

        Parameters
        ----------
        instance : object | None
            Model, or ``None`` when accessed on the class.
        owner : type
            Class of the model.

        Returns
        -------
        Self | Stage[In, Out]
            The descriptor itself on the class, a stage on an instance.
        """
        if instance is None:
            return self
        runtime = cast(ModelRuntime | None, getattr(instance, _RUNTIME_ATTRIBUTE, None))
        return Stage(self._name, lambda batch: self._func(instance, batch), runtime)


# Two overloads because a checker cannot infer In from an omitted `key`, and
# would silently lose the item type of every stage. ModelT stands for the type
# of `self`; `object` in its place would reject every method.
@overload
def batched[ModelT, In, Out](
    *,
    max_batch_size: int = 32,
    max_wait_ms: float = 5.0,
) -> Callable[
    [Callable[[ModelT, list[In]], Iterable[Out]]],  # pyright: ignore[reportInvalidTypeVarUse]
    BatchedMethod[In, Out],
]: ...


@overload
def batched[ModelT, In, Out](
    *,
    max_batch_size: int = 32,
    max_wait_ms: float = 5.0,
    key: Callable[[In], Hashable],
) -> Callable[
    [Callable[[ModelT, list[In]], Iterable[Out]]],  # pyright: ignore[reportInvalidTypeVarUse]
    BatchedMethod[In, Out],
]: ...


def batched[ModelT, In, Out](
    *,
    max_batch_size: int = 32,
    max_wait_ms: float = 5.0,
    key: Callable[[In], Hashable] | None = None,
) -> Callable[
    [Callable[[ModelT, list[In]], Iterable[Out]]],  # pyright: ignore[reportInvalidTypeVarUse]
    BatchedMethod[In, Out],
]:
    """Mark a model method as a stage whose calls are batched across requests.

    The method takes a list of items and returns one output per item, in the
    same order. It always runs in the model's thread, one batch at a time, so
    it needs no locks. Elsewhere in the model it is awaited with one item,
    ``await self.detect(image)``, or with several of the same request,
    ``await self.detect.map(images)``.

    If it raises, the batch is retried in halves to find the item at fault,
    so it must be safe to call again with the same items.

    Parameters
    ----------
    max_batch_size : int
        Most items per call.
    max_wait_ms : float
        How long an item may wait for others while the model is idle.
    key : Callable[[In], Hashable] | None
        Only items with equal keys share a batch, e.g.
        ``lambda image: image.shape``. Must be cheap. By default any items do.

    Returns
    -------
    Callable[[Callable[[ModelT, list[In]], Iterable[Out]]], BatchedMethod[In, Out]]
        Decorator for the method.

    Raises
    ------
    ValueError
        If a limit is out of range.

    Examples
    --------
    >>> class Doubler(Model):
    ...     task = "predict"
    ...
    ...     @batched(max_batch_size=8)
    ...     def forward(self, batch: list[int]) -> list[int]:
    ...         return [2 * item for item in batch]
    >>> Doubler().forward.direct([1, 2, 3])
    [2, 4, 6]
    """
    config = BatchConfig(max_batch_size=max_batch_size, max_wait_ms=max_wait_ms)

    def decorate(func: Callable[[ModelT, list[In]], Iterable[Out]]) -> BatchedMethod[In, Out]:
        """Wrap the method.

        Parameters
        ----------
        func : Callable[[ModelT, list[In]], Iterable[Out]]
            Method to batch.

        Returns
        -------
        BatchedMethod[In, Out]
            Descriptor that replaces it.

        Raises
        ------
        TypeError
            If the method is async: a stage runs in the model's thread.
        """
        if inspect.iscoroutinefunction(func):
            raise TypeError("A batched method must be a plain def, not async def: it runs in the model's thread.")
        # The descriptor binds the function only to instances of the class it
        # is defined in. Keeping ModelT in its type would make every override
        # in a subclass a type error.
        return BatchedMethod(cast(Callable[[object, list[In]], Iterable[Out]], func), config, key)

    return decorate


class Model(Generic[InputT, ParamsT]):
    """Base class of every model, built-in presets included.

    Parametrize it with the input and parameter types to have them checked,
    ``class Detector(Model[Image, DetectParams])``, or leave them out.

    A subclass may define ``__init__`` with its own options and does not need
    to call ``super().__init__()``. Keep ``__init__`` light and read weights
    in :meth:`load`, which runs in the thread that will use them.

    Attributes
    ----------
    task : ClassVar[str]
        What the model does; becomes the endpoint, ``/v1/<task>``. Use a
        built-in name such as ``"detect"`` or invent one, e.g. ``"depth"``.
    input_type : ClassVar[object]
        Type each input is checked against and converted to; ``object``
        accepts anything. Set from the first type argument of the base class.
    params_type : ClassVar[type[Params]]
        Class that validates request parameters. Set from the second type
        argument of the base class.

    Examples
    --------
    >>> class Threshold(Params):
    ...     min_score: float = 0.5
    >>> class Spam(Model[str, Threshold]):
    ...     task = "classify"
    ...
    ...     @batched()
    ...     def score(self, texts: list[str]) -> list[float]:
    ...         return [float("free money" in text) for text in texts]
    ...
    ...     async def run(self, item: str, params: Threshold) -> bool:
    ...         return await self.score(item) >= params.min_score
    >>> Spam.params_type.__name__, sorted(Spam.stages())
    ('Threshold', ['score'])
    """

    task: ClassVar[str]
    input_type: ClassVar[object] = object
    params_type: ClassVar[type[Params]] = Params

    def __init_subclass__(cls) -> None:
        """Check the class when it is defined, not on its first request.

        Raises
        ------
        TypeError
            If ``task`` is not usable in a URL, or a batched method is
            overridden by a plain one, which would silently disable batching.
        """
        super().__init_subclass__()
        _read_type_arguments(cls)
        task = getattr(cls, "task", None)
        if task is not None and not _TASK_PATTERN.fullmatch(task):
            raise TypeError(f"{cls.__name__}.task must match {_TASK_PATTERN.pattern}, got {task!r}.")
        for name, value in vars(cls).items():
            is_stage = any(isinstance(vars(base).get(name), BatchedMethod) for base in cls.__mro__[1:])
            if is_stage and not isinstance(value, BatchedMethod):
                raise TypeError(f"{cls.__name__}.{name} overrides a batched method; decorate it with @batched too.")

    @classmethod
    def stages(cls) -> Mapping[str, BatchedMethod[object, object]]:
        """List the batched methods, inherited ones included.

        Returns
        -------
        Mapping[str, BatchedMethod[object, object]]
            Descriptors by method name.
        """
        found: dict[str, BatchedMethod[object, object]] = {}
        for base in reversed(cls.__mro__):
            for name, value in vars(base).items():
                if isinstance(value, BatchedMethod):
                    found[name] = value
        return found

    def load(self) -> None:
        """Load weights and warm the model up.

        Called once before the first request, in the thread that runs the
        batched methods. Does nothing by default.
        """

    async def run(self, item: InputT, params: ParamsT) -> object:
        """Handle one request.

        By default passes the input to a batched method named ``forward``.
        Override it to add steps or stages. It runs on the event loop, so
        anything that computes for more than about a millisecond belongs in a
        stage or in :meth:`offload`.

        Parameters
        ----------
        item : InputT
            One input, never a batch.
        params : ParamsT
            Validated parameters of this request. They differ between requests
            in a batch, so apply them here or send them along with the item.

        Returns
        -------
        object
            Result for this input.
        """
        forward = cast(Stage[object, object], getattr(self, _DEFAULT_STAGE))
        return await forward(item)

    async def offload[**P, T](self, func: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Run CPU work in the thread pool: decoding, cropping, NMS.

        It helps with code that releases the GIL, as NumPy, OpenCV, and Pillow
        do for large arrays. Pure Python moves off the event loop but still
        competes with it.

        Parameters
        ----------
        func : Callable[P, T]
            Function to run; several calls may run at once.
        *args : P.args
            Its positional arguments.
        **kwargs : P.kwargs
            Its keyword arguments.

        Returns
        -------
        T
            Its result.

        Raises
        ------
        RuntimeError
            If the model is not run by an engine.
        """
        runtime = cast(ModelRuntime | None, getattr(self, _RUNTIME_ATTRIBUTE, None))
        if runtime is None:
            raise RuntimeError("offload() works only while the model is run by anybatch.Engine.")
        return await runtime.offload(lambda: func(*args, **kwargs))


def check_runnable(model: Model[InputT, ParamsT]) -> None:
    """Make sure an engine can run a model.

    Not part of the class definition checks, because an unfinished base class
    is a normal thing to define.

    Parameters
    ----------
    model : Model[InputT, ParamsT]
        Model to check.

    Raises
    ------
    TypeError
        If ``task`` is missing, or there is neither a batched ``forward`` nor
        a custom ``run``.
    """
    cls = type(model)
    if not hasattr(cls, "task"):
        raise TypeError(f'{cls.__name__} has no task; set one on the class, e.g. task = "detect".')
    if cls.run is Model.run and _DEFAULT_STAGE not in cls.stages():
        raise TypeError(f"{cls.__name__} needs a forward method decorated with @batched, or its own run method.")


def attach_runtime(model: Model[InputT, ParamsT], runtime: ModelRuntime | None) -> None:
    """Connect a model to the engine that runs it, or disconnect it.

    Parameters
    ----------
    model : Model[InputT, ParamsT]
        Model to connect.
    runtime : ModelRuntime | None
        The engine's runtime, or ``None`` to disconnect.

    Raises
    ------
    RuntimeError
        If another engine already runs the model.
    """
    if runtime is not None and getattr(model, _RUNTIME_ATTRIBUTE, None) is not None:
        raise RuntimeError(f"This {type(model).__name__} is already run by another engine; create a new instance.")
    setattr(model, _RUNTIME_ATTRIBUTE, runtime)


def _read_type_arguments(cls: type[Model[InputT, ParamsT]]) -> None:
    """Set ``input_type`` and ``params_type`` from ``Model[Input, Parameters]``.

    An argument that is itself a type variable or a string says nothing at
    runtime; the inherited attribute then stays in effect.

    Parameters
    ----------
    cls : type[Model[InputT, ParamsT]]
        Model class being defined.
    """
    for base in get_original_bases(cls):
        origin = get_origin(base)
        if not (isinstance(origin, type) and issubclass(origin, Model)):
            continue
        for argument in get_args(base):
            if isinstance(argument, type) and issubclass(argument, Params):
                cls.params_type = argument
            elif not isinstance(argument, TypeVar | ForwardRef):
                cls.input_type = argument
