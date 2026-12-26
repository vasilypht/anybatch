"""Pipelines of several models: nodes, arrows between them, and branches.

::

    flow = Pipeline("photo", Path, concurrency=32)

    find = flow.add(Detect(yolo), out="boxes", retries=3)
    crop = flow.add(Crop(), out="crops")
    read = flow.add(Read(ocr), each="crops", out="texts")
    whole = flow.add(Read(ocr), inputs={"image": "photo"}, out="text")

    flow.start >> find
    find >> Branch(has_boxes, yes=crop, no=whole)
    crop >> read

    async for outcome in flow.stream(paths):
        print(outcome.get(read) or outcome.get(whole))

Every input has data of its own: a dict that starts with the input and gets
the result of each step under the name in ``out``. A node takes values from it
by the names of the parameters of ``run``, so arrows only say what goes after
what, and a node may use the result of any step before it.

Inputs are independent: while one photo is read, the next is already being
searched for objects, so each server sees requests it can batch.

Prototype: it needs asyncio, and names may still change.
"""

import asyncio
import inspect
import itertools
import logging
import time
import types
from collections import deque
from collections.abc import AsyncGenerator, Callable, Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from typing import (
    Literal,
    Protocol,
    TypeAliasType,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
    overload,
    override,
)

from anybatch_client._protocol import is_retry_owned, retry_delay
from anybatch_client.errors import (
    APIConnectionError,
    APIStatusError,
    ClientError,
    OverloadedError,
    ServerError,
)

_logger = logging.getLogger(__name__)
_GATEWAY_TIMEOUT = 504


class PipelineError(ValueError):
    """The pipeline is put together wrongly; raised before anything runs."""


class StepError(ClientError):
    """A step failed for one input; the original error is ``__cause__``.

    Parameters
    ----------
    step : str
        Name of the step.
    cause : Exception
        What the node raised.
    """

    def __init__(self, step: str, cause: Exception) -> None:
        super().__init__(f"{step} failed: {type(cause).__name__}: {cause}")
        self.step: str = step


class Node:
    """One unit of work; subclass it and write ``run``.

    ``run`` may be ``async``, for calls of a model, or a plain method, for work
    on the CPU, which then runs in a thread. Its parameters are names from the
    data of the pipeline; one with a default may be missing there. One node
    serves many inputs at once, so ``run`` must not keep state in ``self``.

    Examples
    --------
    ::

        class Detect(Node):
            def __init__(self, client: AsyncClient) -> None:
                self.client = client

            async def run(self, photo: Path) -> list[Detection]:
                return (await self.client.detect(photo)).detections
    """


class _AsyncNode[ValueT](Protocol):
    """A node whose ``run`` is awaited."""

    @property
    def run(self) -> Callable[..., Coroutine[object, object, ValueT]]:
        """Get the work of the node.

        Returns
        -------
        Callable[..., Coroutine[object, object, ValueT]]
            The method.
        """
        ...


class _SyncNode[ValueT](Protocol):
    """A node whose ``run`` is a plain method."""

    @property
    def run(self) -> Callable[..., ValueT]:
        """Get the work of the node.

        Returns
        -------
        Callable[..., ValueT]
            The method.
        """
        ...


@dataclass(frozen=True, slots=True)
class Event:
    """What a callback is told about a step.

    Attributes
    ----------
    step : str
        Name of the step.
    input_index : int
        Position of the input in the stream.
    item : int | None
        Position of the element, if the step runs for each one.
    attempt : int
        Number of the attempt, from 1.
    seconds : float
        Time since the step started.
    error : Exception | None
        What went wrong, for ``on_retry`` and ``on_error``.
    """

    step: str
    input_index: int
    item: int | None = None
    attempt: int = 1
    seconds: float = 0.0
    error: Exception | None = None


class Callback:
    """Told about the progress; override the methods you need.

    Pass it to a ``Pipeline`` to hear about all steps, or to ``add`` for one.
    The methods run in the event loop, so they must be quick. An error in one
    is logged and does not stop the pipeline.
    """

    def on_start(self, event: Event) -> None:
        """Hear that a step starts.

        Parameters
        ----------
        event : Event
            The step and the input.
        """

    def on_success(self, event: Event) -> None:
        """Hear that a step is done.

        Parameters
        ----------
        event : Event
            The step and the time it took.
        """

    def on_retry(self, event: Event) -> None:
        """Hear that an attempt failed and another one follows.

        Retries that a client makes by itself, in a step without ``retries``,
        are not reported.

        Parameters
        ----------
        event : Event
            The failed attempt and its error.
        """

    def on_error(self, event: Event) -> None:
        """Hear that a step failed for good.

        Parameters
        ----------
        event : Event
            The step and its error.
        """

    def on_finish(self, outcome: "Outcome[object]") -> None:
        """Hear that an input went through the whole pipeline, or failed.

        Parameters
        ----------
        outcome : Outcome[object]
            Its results.
        """


@dataclass(frozen=True, slots=True)
class _Signature:
    """What a function takes from the data and gives back.

    Attributes
    ----------
    params : dict[str, object]
        Type of each parameter, ``object`` if it is not annotated.
    optional : frozenset[str]
        Parameters with a default.
    returns : object
        Type of the result.
    """

    params: dict[str, object]
    optional: frozenset[str]
    returns: object


class _Source:
    """Something an arrow can start from.

    Parameters
    ----------
    flow : _Graph
        Where the arrows are kept.
    name : str
        Name in messages and in the diagram.
    """

    def __init__(self, flow: "_Graph", name: str) -> None:
        self._flow: _Graph = flow
        self.name: str = name

    @overload
    def __rshift__[TargetT: "Step[object]"](self, target: TargetT) -> TargetT: ...

    @overload
    def __rshift__(self, target: "Branch") -> None: ...

    def __rshift__(self, target: "Step[object] | Branch") -> "Step[object] | None":
        """Draw an arrow: `target` runs after this step.

        Parameters
        ----------
        target : Step[object] | Branch
            The next step, or a choice between several.

        Returns
        -------
        Step[object] | None
            The next step, so that arrows can be chained; nothing after a
            branch, since it has several ends.
        """
        if isinstance(target, Branch):
            self._flow.branch(self, target)
            return None
        self._flow.connect(self, target)
        return target


@dataclass(frozen=True, slots=True)
class _Options:
    """How a step runs; see ``Pipeline.add`` for the meaning.

    Attributes
    ----------
    run : Callable[..., object]
        Work of the node.
    signature : _Signature
        Its parameters and result.
    names : dict[str, str]
        Name in the data for each parameter.
    each : str | None
        Parameter that gets one element at a time.
    out : str | None
        Name of the result in the data.
    retries : int | None
        Repeats after a failure.
    retry_on : tuple[type[Exception], ...]
        More errors worth a repeat.
    timeout : float | None
        Seconds for an attempt.
    concurrency : int | None
        Calls at a time.
    callbacks : tuple[Callback, ...]
        Listeners of this step only.
    """

    run: Callable[..., object]
    signature: _Signature
    names: dict[str, str]
    each: str | None
    out: str | None
    retries: int | None
    retry_on: tuple[type[Exception], ...]
    timeout: float | None
    concurrency: int | None
    callbacks: tuple[Callback, ...]


class Step[ValueT](_Source):
    """A node in a pipeline, made by ``Pipeline.add``.

    ``outcome[step]`` is its result, with the type ``run`` declares.

    Parameters
    ----------
    flow : _Graph
        Graph the step belongs to.
    name : str
        Name in messages and in the diagram.
    options : _Options
        How it runs.
    """

    def __init__(self, flow: "_Graph", name: str, options: _Options) -> None:
        super().__init__(flow, name)
        self.options: _Options = options


class Branch:
    """A choice of the next step.

    Parameters
    ----------
    choose : Callable[..., bool | str]
        Takes values from the data by name, like a node, and returns the name
        of a branch; ``True`` and ``False`` stand for ``yes`` and ``no``. It
        runs in the event loop, so it must be quick.
    **branches : Step[object] | None
        First step of each branch, or ``None`` to end there. All of them are
        known in advance, so they are checked and drawn.

    Raises
    ------
    PipelineError
        If the annotated result of `choose` does not fit the branches.

    Examples
    --------
    ::

        find >> Branch(has_boxes, yes=crop, no=whole)
        kind >> Branch(kind_of, receipt=read_receipt, passport=read_passport, other=None)
    """

    def __init__(self, choose: Callable[..., bool | str], **branches: "Step[object] | None") -> None:
        self.choose: Callable[..., bool | str] = choose
        self.branches: dict[str, Step[object] | None] = branches
        self.name: str = getattr(choose, "__name__", type(choose).__name__)
        self.signature: _Signature = _read_signature(choose)
        returns = _plain_type(self.signature.returns)
        possible: set[object] | None = None
        if returns is bool:
            possible = {"yes", "no"}
        elif get_origin(returns) is Literal:
            possible = set(get_args(returns))
        if possible is not None and possible != set(branches):
            raise PipelineError(
                f"{self.name} chooses between {sorted(map(str, possible))}, but the branches are {sorted(branches)}."
            )

    def pick(self, arguments: Mapping[str, object]) -> str:
        """Choose a branch.

        Parameters
        ----------
        arguments : Mapping[str, object]
            Arguments of ``choose``.

        Returns
        -------
        str
            Name of the branch.

        Raises
        ------
        LookupError
            If there is no such branch.
        """
        label = self.choose(**arguments)
        if isinstance(label, bool):
            label = "yes" if label else "no"
        if label not in self.branches:
            raise LookupError(f"There is no branch {label!r}, only {sorted(self.branches)}.")
        return label


@dataclass(frozen=True, slots=True)
class Outcome[InputT]:
    """What became of one input.

    Attributes
    ----------
    index : int
        Position of the input in the stream.
    input : InputT
        The input itself.
    data : Mapping[str, object]
        The input and the results of steps with ``out``, by name.
    error : StepError | None
        Why the input failed, or ``None``.
    seconds : float
        Time it took.
    """

    index: int
    input: InputT
    data: Mapping[str, object]
    error: StepError | None
    seconds: float
    _results: Mapping[_Source, object] = field(repr=False)

    def __getitem__[ValueT](self, step: Step[ValueT]) -> ValueT:
        """Get the result of a step.

        Parameters
        ----------
        step : Step[ValueT]
            What ``Pipeline.add`` returned.

        Returns
        -------
        ValueT
            Its result.

        Raises
        ------
        StepError
            If the input failed before the step was done.
        KeyError
            If a branch went past the step.
        """
        if step in self._results:
            return cast(ValueT, self._results[step])
        if self.error is not None:
            raise self.error
        raise KeyError(f"{step.name} did not run for this input; get() returns None then.")

    def get[ValueT](self, step: Step[ValueT]) -> ValueT | None:
        """Get the result of a step that a branch may have gone past.

        Parameters
        ----------
        step : Step[ValueT]
            What ``Pipeline.add`` returned.

        Returns
        -------
        ValueT | None
            Its result, or ``None`` if it did not run.

        Raises
        ------
        StepError
            If the input failed: ``None`` would hide that.
        """
        if self.error is not None:
            raise self.error
        return self[step] if step in self._results else None


@dataclass(frozen=True, slots=True)
class _Arrow:
    """Permission for a step to run after another.

    Attributes
    ----------
    source : _Source
        Where it starts.
    target : Step[object]
        Where it leads.
    branch : Branch | None
        The choice it depends on, if any.
    label : str
        Name of the branch.
    """

    source: _Source
    target: Step[object]
    branch: Branch | None = None
    label: str = ""


class _Graph:
    """Steps and arrows of one pipeline, without running them.

    Parameters
    ----------
    input_name : str
        Name of the input in the data.
    input_type : object
        Its type.
    """

    def __init__(self, input_name: str, input_type: object) -> None:
        self.input_name: str = input_name
        self.input_type: object = input_type
        self.start: _Source = _Source(self, input_name)
        self.steps: list[Step[object]] = []
        self.arrows: list[_Arrow] = []
        self.branches: list[tuple[_Source, Branch]] = []

    def connect(self, source: _Source, target: Step[object], branch: Branch | None = None, label: str = "") -> None:
        """Add an arrow.

        Parameters
        ----------
        source : _Source
            Where it starts.
        target : Step[object]
            Where it leads.
        branch : Branch | None
            The choice it depends on, if any.
        label : str
            Name of the branch.

        Raises
        ------
        PipelineError
            If the step is from another pipeline.
        """
        if target not in self.steps:
            raise PipelineError(f"{target.name} belongs to another pipeline.")
        self.arrows.append(_Arrow(source, target, branch, label))

    def branch(self, source: _Source, branch: Branch) -> None:
        """Add a choice after a step.

        Parameters
        ----------
        source : _Source
            The step it follows.
        branch : Branch
            The choice.
        """
        self.branches.append((source, branch))
        for label, target in branch.branches.items():
            if target is not None:
                self.connect(source, target, branch, label)

    def ancestors(self) -> dict[_Source, set[_Source]]:
        """Find what is always finished before each step.

        Returns
        -------
        dict[_Source, set[_Source]]
            All steps before each one, the start included, in an order in
            which they can run.

        Raises
        ------
        PipelineError
            If nothing leads to a step, or arrows form a circle.
        """
        parents: dict[_Source, set[_Source]] = {step: set() for step in self.steps}
        for arrow in self.arrows:
            parents[arrow.target].add(arrow.source)
        lonely = [step.name for step, sources in parents.items() if not sources]
        if lonely:
            raise PipelineError(f"No arrow leads to {', '.join(lonely)}; begin with flow.start >> step.")
        try:
            order = list(TopologicalSorter(parents).static_order())
        except CycleError as exc:
            circle = cast(Sequence[_Source], exc.args[1])
            raise PipelineError(f"The arrows form a circle: {' >> '.join(step.name for step in circle)}.") from exc
        before: dict[_Source, set[_Source]] = {self.start: set()}
        for step in order:
            if step is not self.start:
                before[step] = set[_Source]().union(*(before[parent] | {parent} for parent in parents[step]))
        return before

    def check(self) -> dict[_Source, set[_Source]]:
        """Find mistakes that would otherwise show up in the middle of a run.

        Every combination of branches is walked through, because a value may be
        there on one way to a step and missing on another. Their number doubles
        with each branch, which is fine for the few that a pipeline has.

        Returns
        -------
        dict[_Source, set[_Source]]
            What ``ancestors`` returns.
        """
        before = self.ancestors()
        choices = [[(branch, label) for label in branch.branches] for _, branch in self.branches]
        for chosen in itertools.product(*choices):
            taken = dict(chosen)
            ran: set[_Source] = {self.start}
            for step in before:
                arrows = (arrow for arrow in self.arrows if arrow.target is step and arrow.source in ran)
                if any(arrow.branch is None or taken[arrow.branch] == arrow.label for arrow in arrows):
                    ran.add(step)
            self._check_way(ran, before)
        return before

    def _check_way(self, ran: set[_Source], before: Mapping[_Source, set[_Source]]) -> None:
        """Check names and types for one combination of branches.

        Parameters
        ----------
        ran : set[_Source]
            The steps that run.
        before : Mapping[_Source, set[_Source]]
            All steps before each one.

        Raises
        ------
        PipelineError
            If two steps give the same name.
        """
        given: dict[str, _Source] = {self.input_name: self.start}
        for step in before:
            if step in ran and isinstance(step, Step) and (out := step.options.out):
                if out in given:
                    raise PipelineError(f"{given[out].name} and {step.name} can both run and both give {out!r}.")
                given[out] = step
        for step in ran:
            known = {name: _given_type(source, self) for name, source in given.items() if source in before[step]}
            if isinstance(step, Step):
                options = step.options
                _check_arguments(step.name, options.signature, options.names, options.each, known)
            # A choice after a step may look at its result too.
            known |= {name: _given_type(source, self) for name, source in given.items() if source is step}
            for source, branch in self.branches:
                if source is step:
                    _check_arguments(branch.name, branch.signature, {}, None, known)

    def draw(self) -> str:
        """Describe the graph for Mermaid.

        Returns
        -------
        str
            A flowchart.
        """
        ids: dict[object, str] = {self.start: "start"}
        lines = ["flowchart TD", f'    start(["{self.input_name}"])']
        for number, step in enumerate(self.steps, 1):
            ids[step] = f"s{number}"
            options = step.options
            label = f"<b>{step.name}</b>"
            if options.each:
                label += f"<br/>for each of {options.names[options.each]}"
            if options.out:
                label += f"<br/>gives {options.out}"
            if options.retries:
                label += f"<br/>retries: {options.retries}"
            lines.append(f'    s{number}[["{label}"]]' if options.each else f'    s{number}["{label}"]')
        for number, (source, branch) in enumerate(self.branches, 1):
            ids[branch] = f"b{number}"
            lines += [f'    b{number}{{"{branch.name}?"}}', f"    {ids[source]} --> b{number}"]
            for label, target in branch.branches.items():
                end = ids[target] if target else f'e{number}_{label}(["end"])'
                lines.append(f'    b{number} -- "{label}" --> {end}')
        lines += [f"    {ids[arrow.source]} --> {ids[arrow.target]}" for arrow in self.arrows if not arrow.branch]
        return "\n".join(lines)


@dataclass(slots=True)
class _InputRun:
    """State of one input on its way through the graph.

    Attributes
    ----------
    index : int
        Position of the input.
    data : dict[str, object]
        Values by name.
    results : dict[_Source, object]
        Values by step.
    finished : dict[_Source, asyncio.Event]
        Set when a step is done or passed by.
    taken : dict[Branch, str]
        Branches chosen so far.
    limits : Mapping[_Source, asyncio.Semaphore]
        Limits of steps with ``concurrency``, shared by all inputs.
    """

    index: int
    data: dict[str, object]
    results: dict[_Source, object]
    finished: dict[_Source, asyncio.Event]
    taken: dict[Branch, str]
    limits: Mapping[_Source, asyncio.Semaphore]


class Pipeline[InputT]:
    """Steps that every input goes through.

    Parameters
    ----------
    input_name : str
        Name under which nodes find the input.
    input_type : type[InputT]
        Its type; the nodes that take it are checked against it.
    concurrency : int
        Inputs in work at a time. More of them fill the batches of the
        servers better, but stay in memory.
    callbacks : Sequence[Callback]
        Told about all steps.

    Attributes
    ----------
    start : _Source
        Where the arrows begin.
    """

    def __init__(
        self,
        input_name: str,
        input_type: type[InputT],
        *,
        concurrency: int = 32,
        callbacks: Sequence[Callback] = (),
    ) -> None:
        if concurrency < 1:
            raise PipelineError(f"concurrency must be at least 1, got {concurrency}.")
        self._graph: _Graph = _Graph(input_name, input_type)
        self._concurrency: int = concurrency
        self._callbacks: tuple[Callback, ...] = tuple(callbacks)
        self.start: _Source = self._graph.start

    @overload
    def add[ValueT](
        self,
        node: _AsyncNode[ValueT],
        *,
        out: str | None = None,
        inputs: Mapping[str, str] | None = None,
        each: None = None,
        retries: int | None = None,
        retry_on: tuple[type[Exception], ...] = (),
        timeout: float | None = None,
        concurrency: int | None = None,
        callbacks: Sequence[Callback] = (),
        name: str | None = None,
    ) -> Step[ValueT]: ...

    @overload
    def add[ValueT](
        self,
        node: _AsyncNode[ValueT],
        *,
        out: str | None = None,
        inputs: Mapping[str, str] | None = None,
        each: str,
        retries: int | None = None,
        retry_on: tuple[type[Exception], ...] = (),
        timeout: float | None = None,
        concurrency: int | None = None,
        callbacks: Sequence[Callback] = (),
        name: str | None = None,
    ) -> Step[list[ValueT]]: ...

    @overload
    def add[ValueT](
        self,
        node: _SyncNode[ValueT],
        *,
        out: str | None = None,
        inputs: Mapping[str, str] | None = None,
        each: None = None,
        retries: int | None = None,
        retry_on: tuple[type[Exception], ...] = (),
        timeout: float | None = None,
        concurrency: int | None = None,
        callbacks: Sequence[Callback] = (),
        name: str | None = None,
    ) -> Step[ValueT]: ...

    @overload
    def add[ValueT](
        self,
        node: _SyncNode[ValueT],
        *,
        out: str | None = None,
        inputs: Mapping[str, str] | None = None,
        each: str,
        retries: int | None = None,
        retry_on: tuple[type[Exception], ...] = (),
        timeout: float | None = None,
        concurrency: int | None = None,
        callbacks: Sequence[Callback] = (),
        name: str | None = None,
    ) -> Step[list[ValueT]]: ...

    def add(
        self,
        node: _SyncNode[object],
        *,
        out: str | None = None,
        inputs: Mapping[str, str] | None = None,
        each: str | None = None,
        retries: int | None = None,
        retry_on: tuple[type[Exception], ...] = (),
        timeout: float | None = None,
        concurrency: int | None = None,
        callbacks: Sequence[Callback] = (),
        name: str | None = None,
    ) -> Step[object]:
        """Add a node; it runs once arrows lead to it.

        A step with several arrows waits for all of them. It is passed by only
        if none of the steps before it ran, so branches can meet again.

        Parameters
        ----------
        node : _SyncNode[object]
            Usually a ``Node``. The same node may be added more than once.
        out : str | None
            Name for the result in the data. Without it only
            ``outcome[step]`` has the result.
        inputs : Mapping[str, str] | None
            Names in the data for parameters of ``run`` that are called
            differently, such as ``{"image": "photo"}``.
        each : str | None
            Name of a list in the data. The node runs for all its elements at
            the same time, gets each one as its first parameter, and the
            result is the list of results.
        retries : int | None
            How often to repeat after a passing error: no connection, a full
            queue, a failed model, or `timeout`. The clients inside then do
            not repeat requests themselves, so 3 means at most 4 requests.
            ``None`` leaves retries to the clients.
        retry_on : tuple[type[Exception], ...]
            Other errors worth a repeat, for code of your own.
        timeout : float | None
            Seconds for each attempt. A plain ``run`` cannot be interrupted:
            the pipeline moves on, but its thread works to the end.
        concurrency : int | None
            Calls of this node at a time, over all inputs. Useful with `each`,
            when 32 photos turn into hundreds of crops.
        callbacks : Sequence[Callback]
            Told about this step only, after those of the pipeline.
        name : str | None
            Name in messages; the class of the node by default.

        Returns
        -------
        Step[object]
            Handle for arrows and for ``outcome[step]``.

        Raises
        ------
        PipelineError
            If an option does not fit the node.
        """
        base = name or type(node).__name__
        taken = {step.name for step in self._graph.steps}
        if name in taken:
            raise PipelineError(f"There already is a step {name!r}.")
        unique = next(found for n in itertools.count(1) if (found := base if n == 1 else f"{base} {n}") not in taken)
        signature = _read_signature(node.run)
        names = {param: param for param in signature.params}
        unknown = (inputs or {}).keys() - names.keys()
        if unknown:
            raise PipelineError(f"{unique}.run has no parameter {', '.join(sorted(unknown))}.")
        names.update(inputs or {})
        each_param = None
        if each is not None:
            if not names:
                raise PipelineError(f"{unique}.run needs a parameter for the elements of {each!r}.")
            each_param = next(iter(names))
            names[each_param] = each
        if (retries is not None and retries < 0) or (concurrency is not None and concurrency < 1):
            raise PipelineError(f"{unique}: retries cannot be negative, and concurrency must be at least 1.")
        options = _Options(
            run=node.run,
            signature=signature,
            names=names,
            each=each_param,
            out=out,
            retries=retries,
            retry_on=retry_on,
            timeout=timeout,
            concurrency=concurrency,
            callbacks=(*self._callbacks, *callbacks),
        )
        step = Step[object](self._graph, unique, options)
        self._graph.steps.append(step)
        return step

    def check(self) -> None:
        """Find mistakes without running anything.

        ``run`` and ``stream`` do it first. It reports steps without arrows,
        circles, names that no earlier step gives, and types that do not fit.
        """
        _ = self._graph.check()  # The order of the steps matters only to a run.

    def draw(self) -> str:
        """Describe the pipeline as a Mermaid flowchart.

        GitHub and many editors show it as a picture in a ``mermaid`` block.

        Returns
        -------
        str
            Text of the flowchart.
        """
        self.check()
        return self._graph.draw()

    async def run(self, value: InputT) -> Outcome[InputT]:
        """Put one input through the pipeline.

        Parameters
        ----------
        value : InputT
            The input.

        Returns
        -------
        Outcome[InputT]
            Its results; look at ``error``, as nothing is raised.
        """
        return await self._process(0, value, self._graph.check(), self._limits())

    async def stream(self, values: Iterable[InputT]) -> AsyncGenerator[Outcome[InputT], None]:
        """Put many inputs through the pipeline at the same time.

        Parameters
        ----------
        values : Iterable[InputT]
            The inputs; read only as fast as they are processed.

        Yields
        ------
        Outcome[InputT]
            One for each input, in their order. A failed input has ``error``
            set and does not stop the others.
        """
        before, limits = self._graph.check(), self._limits()
        # Finished outcomes wait here for the oldest one, so a slow input can
        # hold up the start of new ones, but memory stays bounded.
        running: deque[asyncio.Task[Outcome[InputT]]] = deque()
        try:
            for index, value in enumerate(values):
                if len(running) >= self._concurrency:
                    yield await running.popleft()
                running.append(asyncio.create_task(self._process(index, value, before, limits)))
            while running:
                yield await running.popleft()
        finally:
            for task in running:
                _ = task.cancel()  # False only for a finished task.
            # The results are of no use to anyone; only wait for the end.
            _ = await asyncio.gather(*running, return_exceptions=True)

    async def _process(
        self,
        index: int,
        value: InputT,
        before: Mapping[_Source, set[_Source]],
        limits: Mapping[_Source, asyncio.Semaphore],
    ) -> Outcome[InputT]:
        """Run all steps for one input.

        Parameters
        ----------
        index : int
            Position of the input.
        value : InputT
            The input.
        before : Mapping[_Source, set[_Source]]
            All steps before each one.
        limits : Mapping[_Source, asyncio.Semaphore]
            Limits shared by all inputs.

        Returns
        -------
        Outcome[InputT]
            The results, or the first error.
        """
        started = time.monotonic()
        finished = {step: asyncio.Event() for step in before}
        run = _InputRun(index, {self._graph.input_name: value}, {}, finished, {}, limits)
        error: StepError | None = None
        try:
            async with asyncio.TaskGroup() as group:
                for step in before:
                    _ = group.create_task(self._visit(step, before[step], run))  # The group waits for it.
        except* StepError as failed:
            error = cast(StepError, _first_error(failed))
        outcome = Outcome(index, value, run.data, error, time.monotonic() - started, run.results)
        for callback in self._callbacks:
            _notify(callback.on_finish, outcome)
        return outcome

    async def _visit(self, step: _Source, before: set[_Source], run: _InputRun) -> None:
        """Wait for the steps before this one, then run it or pass it by.

        Parameters
        ----------
        step : _Source
            The step, or the start.
        before : set[_Source]
            All steps before it.
        run : _InputRun
            State of the input.
        """
        for earlier in before:
            _ = await run.finished[earlier].wait()  # Always true.
        visible = {self._graph.input_name} | {
            earlier.options.out for earlier in before if isinstance(earlier, Step) and earlier.options.out
        }
        # Only results of earlier steps: others may or may not be there yet.
        data = {name: value for name, value in run.data.items() if name in visible}
        if isinstance(step, Step):
            if not self._is_reached(step, run):
                run.finished[step].set()
                return
            result = await self._execute(step, data, run)
            run.results[step] = result
            if step.options.out:
                run.data[step.options.out] = data[step.options.out] = result
        for source, branch in self._graph.branches:
            if source is step:
                self._choose(branch, data, run)
        run.finished[step].set()

    def _is_reached(self, step: _Source, run: _InputRun) -> bool:
        """Tell whether any arrow to a step was followed.

        Parameters
        ----------
        step : _Source
            The step; those before it are finished.
        run : _InputRun
            State of the input.

        Returns
        -------
        bool
            False if the step has to be passed by.
        """
        return any(
            (arrow.source is self.start or arrow.source in run.results)
            and (arrow.branch is None or run.taken[arrow.branch] == arrow.label)
            for arrow in self._graph.arrows
            if arrow.target is step
        )

    def _choose(self, branch: Branch, data: Mapping[str, object], run: _InputRun) -> None:
        """Choose a branch for one input.

        Parameters
        ----------
        branch : Branch
            The choice.
        data : Mapping[str, object]
            Values it may use.
        run : _InputRun
            State of the input.

        Raises
        ------
        StepError
            If the function fails or names an unknown branch.
        """
        try:
            run.taken[branch] = branch.pick({name: data[name] for name in branch.signature.params if name in data})
        except Exception as exc:
            for callback in self._callbacks:
                _notify(callback.on_error, Event(branch.name, run.index, error=exc))
            raise StepError(branch.name, exc) from exc

    async def _execute(self, step: Step[object], data: Mapping[str, object], run: _InputRun) -> object:
        """Run a step for one input and report it.

        Parameters
        ----------
        step : Step[object]
            The step.
        data : Mapping[str, object]
            Values it may use.
        run : _InputRun
            State of the input.

        Returns
        -------
        object
            Its result; a list if it runs for each element.

        Raises
        ------
        StepError
            If it failed for good.
        """
        options, started = step.options, time.monotonic()
        arguments = {param: data[name] for param, name in options.names.items() if name in data}
        for callback in options.callbacks:
            _notify(callback.on_start, Event(step.name, run.index))
        try:
            if options.each is None:
                result = await self._attempt(step, arguments, run, None)
            else:
                elements = cast(Iterable[object], arguments[options.each])
                async with asyncio.TaskGroup() as group:
                    tasks = [
                        group.create_task(self._attempt(step, {**arguments, options.each: element}, run, item))
                        for item, element in enumerate(elements)
                    ]
                result = [task.result() for task in tasks]
        except Exception as exc:
            error = _first_error(exc)
            event = Event(step.name, run.index, seconds=time.monotonic() - started, error=error)
            for callback in options.callbacks:
                _notify(callback.on_error, event)
            raise StepError(step.name, error) from error
        for callback in options.callbacks:
            _notify(callback.on_success, Event(step.name, run.index, seconds=time.monotonic() - started))
        return result

    async def _attempt(
        self, step: Step[object], arguments: Mapping[str, object], run: _InputRun, item: int | None
    ) -> object:
        """Call a node, repeating it after passing errors.

        Parameters
        ----------
        step : Step[object]
            The step.
        arguments : Mapping[str, object]
            Arguments of ``run``.
        run : _InputRun
            State of the input.
        item : int | None
            Position of the element, for a step that runs for each one.

        Returns
        -------
        object
            What the node returned.
        """
        options, started = step.options, time.monotonic()
        for attempt in itertools.count():
            token = is_retry_owned.set(options.retries is not None)
            try:
                if step not in run.limits:
                    return await _call(options, arguments)
                async with run.limits[step]:
                    return await _call(options, arguments)
            except Exception as exc:
                if attempt >= (options.retries or 0) or not _is_passing(exc, options.retry_on):
                    raise
                error = exc
            finally:
                is_retry_owned.reset(token)
            event = Event(step.name, run.index, item, attempt + 1, time.monotonic() - started, error)
            for callback in options.callbacks:
                _notify(callback.on_retry, event)
            retry_after = error.retry_after if isinstance(error, APIStatusError) else None
            await self._sleep(retry_delay(attempt, retry_after))
        raise AssertionError("The loop ends with a result or an error.")

    async def _sleep(self, seconds: float) -> None:
        """Wait before a retry; tests replace it.

        Parameters
        ----------
        seconds : float
            How long.
        """
        await asyncio.sleep(seconds)

    def _limits(self) -> dict[_Source, asyncio.Semaphore]:
        """Create the limits of a run; a semaphore belongs to one event loop.

        Returns
        -------
        dict[_Source, asyncio.Semaphore]
            One for each step with ``concurrency``.
        """
        limited = ((step, step.options.concurrency) for step in self._graph.steps)
        return {step: asyncio.Semaphore(limit) for step, limit in limited if limit is not None}

    @override
    def __repr__(self) -> str:
        """Show the steps.

        Returns
        -------
        str
            Such as ``Pipeline(photo: Detect, Crop, Read)``.
        """
        return f"Pipeline({self._graph.input_name}: {', '.join(step.name for step in self._graph.steps)})"


async def _call(options: _Options, arguments: Mapping[str, object]) -> object:
    """Call a node once, in a thread if it is not async.

    Parameters
    ----------
    options : _Options
        The node and its timeout.
    arguments : Mapping[str, object]
        Arguments of ``run``.

    Returns
    -------
    object
        What it returned.

    Raises
    ------
    TimeoutError
        If it took too long.
    """
    limit = asyncio.timeout(options.timeout)
    try:
        async with limit:
            if inspect.iscoroutinefunction(options.run):
                return await options.run(**arguments)
            return await asyncio.to_thread(options.run, **arguments)
    except TimeoutError as exc:
        if limit.expired():
            raise TimeoutError(f"no result within {options.timeout:g} s") from exc
        raise


def _is_passing(error: Exception, retry_on: tuple[type[Exception], ...]) -> bool:
    """Tell whether a repeat may help.

    Parameters
    ----------
    error : Exception
        What the node raised.
    retry_on : tuple[type[Exception], ...]
        Errors the author of the pipeline named.

    Returns
    -------
    bool
        False for a wrong request or a bug, which would fail again, and for
        status 504: the server already spent its whole time limit on it.
    """
    if isinstance(error, retry_on):
        return True
    if isinstance(error, APIStatusError) and error.status == _GATEWAY_TIMEOUT:
        return False
    return isinstance(error, (APIConnectionError, OverloadedError, ServerError, TimeoutError))


def _first_error(error: Exception) -> Exception:
    """Get the error that stopped a task group.

    Parameters
    ----------
    error : Exception
        Any error, a group included.

    Returns
    -------
    Exception
        The first one in the group, or `error` itself.
    """
    while isinstance(error, ExceptionGroup):
        error = error.exceptions[0]
    return error


def _notify[ArgumentT](method: Callable[[ArgumentT], None], argument: ArgumentT) -> None:
    """Call a callback without letting its errors into the pipeline.

    Parameters
    ----------
    method : Callable[[ArgumentT], None]
        Method of a callback.
    argument : ArgumentT
        What it is told.
    """
    try:
        method(argument)
    except Exception:
        _logger.exception("A pipeline callback failed.")


def _read_signature(function: Callable[..., object]) -> _Signature:
    """Read names and types of the parameters of a function.

    Parameters
    ----------
    function : Callable[..., object]
        ``run`` of a node, or a function that chooses a branch.

    Returns
    -------
    _Signature
        What it takes and returns.

    Raises
    ------
    PipelineError
        If it takes ``*args`` or ``**kwargs``, which name nothing.
    """
    hints = get_type_hints(function if hasattr(function, "__annotations__") else type(function).__call__)
    params = inspect.signature(function).parameters
    if any(param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD) for param in params.values()):
        raise PipelineError(f"{getattr(function, '__qualname__', function)} must name its parameters, without *args.")
    return _Signature(
        params={name: hints.get(name, object) for name in params},
        optional=frozenset(name for name, param in params.items() if param.default is not param.empty),
        returns=hints.get("return", object),
    )


def _given_type(source: _Source, graph: _Graph) -> object:
    """Find the type of what a step puts into the data.

    Parameters
    ----------
    source : _Source
        A step, or the start.
    graph : _Graph
        The graph, for the type of the input.

    Returns
    -------
    object
        The type; ``object`` if it is unknown.
    """
    if not isinstance(source, Step):
        return graph.input_type
    returns = source.options.signature.returns
    return types.GenericAlias(list, (returns,)) if source.options.each else returns


def _check_arguments(
    owner: str, signature: _Signature, names: Mapping[str, str], each: str | None, known: Mapping[str, object]
) -> None:
    """Check that all parameters get a value of the right type.

    Parameters
    ----------
    owner : str
        Name of the step or the function, for the message.
    signature : _Signature
        What it takes.
    names : Mapping[str, str]
        Name in the data for parameters that are called differently.
    each : str | None
        Parameter that gets an element of a list.
    known : Mapping[str, object]
        Type of each value that is there.

    Raises
    ------
    PipelineError
        If a value is missing or has another type.
    """
    for param, wanted in signature.params.items():
        name = names.get(param, param)
        if name not in known:
            if param in signature.optional and param != each:
                continue
            raise PipelineError(f"{owner} needs {name!r}, but before it there are only: {', '.join(sorted(known))}.")
        given = known[name]
        if param == each:
            arguments = get_args(_plain_type(given))
            given = arguments[0] if arguments else object
        if not _fits(given, wanted):
            raise PipelineError(f"{owner} takes {param}: {_type_name(wanted)}, but {name!r} is {_type_name(given)}.")


def _plain_type(kind: object) -> object:
    """Look behind the name of a type alias.

    Parameters
    ----------
    kind : object
        A type.

    Returns
    -------
    object
        What a ``type X = ...`` stands for; other types as they are.
    """
    while isinstance(kind, TypeAliasType):
        kind = kind.__value__
    return kind


def _fits(given: object, wanted: object) -> bool:
    """Compare two types, in favor of the author when in doubt.

    A type checker would be stricter. This one must never refuse a pipeline
    that works, so what it does not understand fits.

    Parameters
    ----------
    given : object
        Type of a value.
    wanted : object
        Type of a parameter.

    Returns
    -------
    bool
        False only if the value certainly has another type.

    Examples
    --------
    >>> _fits(list[int], list[int]), _fits(list[int], list[str]), _fits(bool, int | None)
    (True, False, True)
    """
    given, wanted = _plain_type(given), _plain_type(wanted)
    if given == wanted or given is object or wanted is object:
        return True
    if get_origin(given) in (Union, types.UnionType):
        return all(_fits(option, wanted) for option in get_args(given))
    if get_origin(wanted) in (Union, types.UnionType):
        return any(_fits(given, option) for option in get_args(wanted))
    if isinstance(given, TypeVar) or isinstance(wanted, TypeVar):
        return True
    given_class, wanted_class = get_origin(given) or given, get_origin(wanted) or wanted
    if given is None or wanted is None or given is types.NoneType or wanted is types.NoneType:
        return {given, wanted} <= {None, types.NoneType}
    if not isinstance(given_class, type) or not isinstance(wanted_class, type):
        return True
    if given_class is int and wanted_class is float:
        return True
    try:
        if not issubclass(given_class, wanted_class):
            return False
    except TypeError:  # A protocol that cannot be checked at runtime.
        return True
    given_args, wanted_args = get_args(given), get_args(wanted)
    # tuple[int, ...] and tuple[int, int] hold different numbers of types.
    if given_class is tuple or len(given_args) != len(wanted_args):
        return True
    return all(_fits(*pair) for pair in zip(given_args, wanted_args, strict=True))


def _type_name(kind: object) -> str:
    """Write a type the way it looks in code.

    Parameters
    ----------
    kind : object
        A type.

    Returns
    -------
    str
        Without the module for a plain class.
    """
    return kind.__name__ if isinstance(kind, type) and not get_args(kind) else str(kind)
