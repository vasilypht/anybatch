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
from typing import (
    Any,
    ClassVar,
    ForwardRef,
    Generic,
    Protocol,
    Self,
    cast,
    get_args,
    get_origin,
    overload,
    runtime_checkable,
)

import structlog
from pydantic import BaseModel, ConfigDict
from typing_extensions import TypeVar

from anybatch.annotations import (
    UnresolvedAnnotationError,
    accepts,
    item_type,
    parameter_type,
    resolve_alias,
    union_members,
)
from anybatch.batcher import BatchConfig, Batcher
from anybatch.context import current_request

_DEFAULT_STAGE = "forward"
_TASK_PATTERN = re.compile(r"[a-z][a-z0-9_-]*")
# Written into the instance by the engine rather than in Model.__init__, so
# that a subclass may define __init__ without calling super().
_RUNTIME_ATTRIBUTE = "_anybatch_runtime"

_logger = structlog.get_logger(__name__)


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


# The defaults are Any, not object and Params: a model without brackets states
# its types in run(), and a checker would reject run(self, image: Image, ...) as
# an override of a method that takes any object.
InputT = TypeVar("InputT", default=Any)
ParamsT = TypeVar("ParamsT", bound=Params, default=Any)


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


@runtime_checkable
class PreparesAhead(Protocol):
    """A model that can start a batch while a device still computes another one.

    Not part of the public API yet; see :class:`Deferred`.
    """

    def set_prepare_ahead(self, wanted: bool | None) -> bool:
        """Turn it on or off; called before ``load``.

        Parameters
        ----------
        wanted : bool | None
            What the operator chose; ``None`` leaves it to the model.

        Returns
        -------
        bool
            Whether it is on. It stays off on a device that cannot do it.
        """
        ...


@runtime_checkable
class LimitsTokens(Protocol):
    """A model that also limits its batches by the total length of their items.

    Not part of the public API yet. The items of all its stages need ``len()``.
    """

    def max_batch_tokens(self) -> int:
        """Tell the limit; called once, after ``load``.

        Returns
        -------
        int
            Most tokens in a batch, next to ``max_batch_size``. An item over
            it runs alone.
        """
        ...


@runtime_checkable
class ShrinksImages(Protocol):
    """A model that shrinks large images anyway and can take them decoded smaller.

    Not part of the public API yet. Such a model has to read the size of an
    image with :func:`anybatch.inputs.full_size`.
    """

    def least_image_scale(self, height: int, width: int) -> float:
        """Tell how small an image may be decoded.

        Called in the CPU pool, after ``load``, for the image as it lies in the
        file and for the same one turned by 90 degrees; the larger scale counts.

        Parameters
        ----------
        height : int
            Height of the image.
        width : int
            Its width.

        Returns
        -------
        float
            The scale to which the model would shrink it. With 1 or more, the
            image is decoded at its full size.
        """
        ...


class Deferred[Out]:
    """Outputs of a batch that a device is still computing.

    A batched method on a GPU spends most of its time waiting for the results.
    If it returns this instead, the wait moves to another thread, and the model
    thread starts the next batch meanwhile. `finish` must only wait for results
    that are already on their way and convert them: whatever it would start on
    the device goes behind the next batch.

    Not part of the public API yet; only the presets use it.

    Parameters
    ----------
    finish : Callable[[], Iterable[Out]]
        Waits for the results and returns one output per item. Called once, in
        a thread of its own; calls for several batches do not overlap.

    Attributes
    ----------
    finish : Callable[[], Iterable[Out]]
        The same function.
    """

    __slots__: tuple[str, ...] = ("finish",)

    def __init__(self, finish: Callable[[], Iterable[Out]]) -> None:
        self.finish: Callable[[], Iterable[Out]] = finish


class Stage[In, Out]:
    """A batched method bound to a model: ``self.detect``.

    Parameters
    ----------
    name : str
        Name of the method.
    call : Callable[[list[In]], Iterable[Out] | Deferred[Out]]
        The method as written, taking a whole batch.
    runtime : ModelRuntime | None
        Runtime of the engine that runs the model; ``None`` outside an engine.
    """

    def __init__(
        self, name: str, call: Callable[[list[In]], Iterable[Out] | Deferred[Out]], runtime: ModelRuntime | None
    ) -> None:
        self._name: str = name
        self._call: Callable[[list[In]], Iterable[Out] | Deferred[Out]] = call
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
        outputs = self.start(batch)
        return list(outputs.finish()) if isinstance(outputs, Deferred) else outputs

    def start(self, batch: list[In]) -> list[Out] | Deferred[Out]:
        """Call the method on a ready batch without waiting for a device.

        Parameters
        ----------
        batch : list[In]
            Items to run together.

        Returns
        -------
        list[Out] | Deferred[Out]
            What the method returned.
        """
        outputs = self._call(batch)
        return outputs if isinstance(outputs, Deferred) else list(outputs)


class BatchedMethod[In, Out]:
    """Descriptor behind :func:`batched`; accessing it gives a :class:`Stage`.

    Parameters
    ----------
    func : Callable[[object, list[In]], Iterable[Out] | Deferred[Out]]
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
        func: Callable[[object, list[In]], Iterable[Out] | Deferred[Out]],
        config: BatchConfig,
        key: Callable[[In], Hashable] | None,
    ) -> None:
        self._func: Callable[[object, list[In]], Iterable[Out] | Deferred[Out]] = func
        self._name: str = getattr(func, "__name__", "stage")
        self.config: BatchConfig = config
        self.key: Callable[[In], Hashable] | None = key
        self.__doc__: str | None = func.__doc__

    def read_item_type(self) -> object:
        """Read the type of one item from the signature of the method.

        Returns
        -------
        object
            ``str`` for ``batch: list[str]``; ``object`` if not annotated.

        Raises
        ------
        UnresolvedAnnotationError
            If the annotation names something that does not exist at runtime.
        """
        return item_type(parameter_type(self._func, 1))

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
    [Callable[[ModelT, list[In]], Iterable[Out] | Deferred[Out]]],  # pyright: ignore[reportInvalidTypeVarUse]
    BatchedMethod[In, Out],
]: ...


@overload
def batched[ModelT, In, Out](
    *,
    max_batch_size: int = 32,
    max_wait_ms: float = 5.0,
    key: Callable[[In], Hashable],
) -> Callable[
    [Callable[[ModelT, list[In]], Iterable[Out] | Deferred[Out]]],  # pyright: ignore[reportInvalidTypeVarUse]
    BatchedMethod[In, Out],
]: ...


def batched[ModelT, In, Out](
    *,
    max_batch_size: int = 32,
    max_wait_ms: float = 5.0,
    key: Callable[[In], Hashable] | None = None,
) -> Callable[
    [Callable[[ModelT, list[In]], Iterable[Out] | Deferred[Out]]],  # pyright: ignore[reportInvalidTypeVarUse]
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
    Callable[[Callable[[ModelT, list[In]], Iterable[Out] | Deferred[Out]]], BatchedMethod[In, Out]]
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

    def decorate(func: Callable[[ModelT, list[In]], Iterable[Out] | Deferred[Out]]) -> BatchedMethod[In, Out]:
        """Wrap the method.

        Parameters
        ----------
        func : Callable[[ModelT, list[In]], Iterable[Out] | Deferred[Out]]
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
        return BatchedMethod(cast(Callable[[object, list[In]], Iterable[Out] | Deferred[Out]], func), config, key)

    return decorate


class _FromSignature:
    """Class attribute whose value comes from the signatures of the model.

    Computed on access rather than when the class is defined, because a quoted
    annotation may name something defined further down the module. Assigning
    the attribute in a subclass, as type arguments do, replaces it.

    Parameters
    ----------
    read : Callable[[type[Model]], object]
        Reads the type from a model class.
    fallback : object
        Value when an annotation cannot be resolved.
    """

    def __init__(self, read: "Callable[[type[Model]], object]", fallback: object) -> None:
        self._read: Callable[[type[Model]], object] = read
        self._fallback: object = fallback

    def __get__(self, instance: object | None, owner: "type[Model]") -> object:
        """Read the type.

        Parameters
        ----------
        instance : object | None
            Model, or ``None`` when accessed on the class.
        owner : type[Model]
            Class of the model.

        Returns
        -------
        object
            The type, or the fallback; :func:`check_runnable` warns about the
            latter.
        """
        try:
            return self._read(owner)
        except UnresolvedAnnotationError:
            return self._fallback


def _signature_input(cls: "type[Model]") -> object:
    """Read what one input is from the method that receives it.

    Parameters
    ----------
    cls : type[Model]
        Model class.

    Returns
    -------
    object
        Type of the first argument of a custom ``run``, else of one item of
        ``forward``; ``object`` if neither is annotated. With a custom
        ``run``, ``forward`` says nothing: it may take prepared items.

    Raises
    ------
    UnresolvedAnnotationError
        If the annotation names something that does not exist at runtime.
    """
    if cls.run is not Model.run:
        return parameter_type(cls.run, 1)
    forward = cls.stages().get(_DEFAULT_STAGE)
    return object if forward is None else forward.read_item_type()


def _signature_params(cls: "type[Model]") -> type[Params]:
    """Read the parameter class from the signature of ``run``.

    Parameters
    ----------
    cls : type[Model]
        Model class.

    Returns
    -------
    type[Params]
        The class, also from ``DetectParams | None``; :class:`Params`, which
        has no fields, if the signature names none.

    Raises
    ------
    UnresolvedAnnotationError
        If the annotation names something that does not exist at runtime.
    """
    if cls.run is Model.run:
        return Params
    for variant in union_members(parameter_type(cls.run, 2)):
        if isinstance(variant, type) and issubclass(variant, Params):
            return variant
    return Params


class Model(Generic[InputT, ParamsT]):
    """Base class of every model, built-in presets included.

    What the model takes is read from its signatures: one input from ``run``,
    or from ``forward`` if there is no ``run``, and parameters from ``run``.
    The types may also be given in brackets,
    ``class Detector(Model[Image, DetectParams])``. This lets a type checker
    check calls of :meth:`Engine.infer <anybatch.engine.Engine.infer>`; the
    signatures must then agree with the brackets.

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
        accepts anything. Set from the first type argument of the base class,
        else from the signatures.
    params_type : ClassVar[type[Params]]
        Class that validates request parameters. Set from the second type
        argument of the base class, else from the signature of ``run``.

    Examples
    --------
    >>> class Threshold(Params):
    ...     min_score: float = 0.5
    >>> class Spam(Model):
    ...     task = "classify"
    ...
    ...     @batched()
    ...     def score(self, texts: list[str]) -> list[float]:
    ...         return [float("free money" in text) for text in texts]
    ...
    ...     async def run(self, item: str, params: Threshold) -> bool:
    ...         return await self.score(item) >= params.min_score
    >>> Spam.input_type.__name__, Spam.params_type.__name__, sorted(Spam.stages())
    ('str', 'Threshold', ['score'])
    """

    task: ClassVar[str]
    input_type: ClassVar[object] = _FromSignature(_signature_input, object)
    # Declared as what reading it gives, so that a subclass may assign a class.
    params_type: ClassVar[type[Params]] = cast(type[Params], _FromSignature(_signature_params, Params))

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

    # Positional-only, so that an override may name its arguments freely.
    async def run(self, item: InputT, params: ParamsT, /) -> object:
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

    def count_tokens(self, count: int) -> None:
        """Add to the tokens of the current request.

        Call it in ``run``, for models that work with tokens. The sum over all
        inputs of the request is returned in ``usage`` as ``prompt_tokens`` and
        ``total_tokens``.

        Parameters
        ----------
        count : int
            Tokens the model reads for this input, special ones included and
            padding not.

        Raises
        ------
        RuntimeError
            If it is called outside a request, for example in a batched method,
            which serves many requests at once.
        """
        request = current_request.get()
        if request is None:
            raise RuntimeError("count_tokens() works only in run(), while the model is run by anybatch.Engine.")
        request.tokens = (request.tokens or 0) + count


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
        If ``task`` is missing, there is neither a batched ``forward`` nor a
        custom ``run``, ``run`` does not take an input and parameters, or a
        signature contradicts the types in brackets.
    """
    cls = type(model)
    if not hasattr(cls, "task"):
        raise TypeError(f'{cls.__name__} has no task; set one on the class, e.g. task = "detect".')
    if cls.run is Model.run and _DEFAULT_STAGE not in cls.stages():
        raise TypeError(f"{cls.__name__} needs a forward method decorated with @batched, or its own run method.")
    try:
        # As the engine calls it, with values standing for the arguments.
        _ = inspect.signature(cls.run).bind(model, None, None)
    except TypeError as exc:
        raise TypeError(
            f"{cls.__name__}.run must take two arguments besides self, the input and the parameters: "
            + "async def run(self, item, params)."
        ) from exc
    _check_signature(cls, "input_type", _signature_input)
    if cls.run is not Model.run:
        _check_signature(cls, "params_type", lambda owner: parameter_type(owner.run, 2))


def _check_signature(cls: type[Model], attribute: str, read: Callable[[type[Model]], object]) -> None:
    """Compare what a method is annotated with to what it will receive.

    An annotation that cannot be resolved is logged, not rejected: the model
    may still work, only without the check.

    Parameters
    ----------
    cls : type[Model]
        Model class.
    attribute : str
        ``"input_type"`` or ``"params_type"``.
    read : Callable[[type[Model]], object]
        Reads the annotation.

    Raises
    ------
    TypeError
        If the method cannot take values of the type.
    """
    try:
        annotated = read(cls)
    except UnresolvedAnnotationError as exc:
        _logger.warning("annotation_unresolved", model=cls.__name__, attribute=attribute, reason=str(exc))
        return
    received: object = getattr(cls, attribute)
    if accepts(annotated, received):
        return
    method = _DEFAULT_STAGE if cls.run is Model.run else "run"
    if isinstance(inspect.getattr_static(cls, attribute), _FromSignature):
        # Only parameters get here: an input type that was read always fits.
        raise TypeError(
            f"{cls.__name__}.run takes parameters as {_type_name(annotated)}; use a subclass of anybatch.Params."
        )
    raise TypeError(
        f"{cls.__name__} declares {_type_name(received)} as its {attribute}, but {method} takes "
        + f"{_type_name(annotated)}. Make them agree, or leave the brackets out of Model[...]."
    )


def _type_name(annotation: object) -> str:
    """Write a type for an error message.

    Parameters
    ----------
    annotation : object
        Any type form.

    Returns
    -------
    str
        ``"str"`` rather than ``"<class 'str'>"``.
    """
    return annotation.__name__ if isinstance(annotation, type) else str(annotation)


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
    runtime, and neither does ``Any``, which also stands for an omitted
    argument; the inherited attribute then stays in effect.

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
            resolved = resolve_alias(argument)
            if isinstance(resolved, type) and issubclass(resolved, Params):
                cls.params_type = resolved
            elif argument is not Any and not isinstance(argument, TypeVar | ForwardRef):
                cls.input_type = argument
