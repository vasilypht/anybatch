"""Runs pipelines with asyncio: concurrency, retries, callbacks, and results.

What a pipeline consists of is described in ``_pipeline_graph``. Nothing here
knows about anybatch: ``anybatch_client.pipeline`` adds what is special about
calls of models.
"""

import asyncio
import inspect
import itertools
import logging
import random
import time
from collections import deque
from collections.abc import AsyncGenerator, Callable, Coroutine, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from typing import (
    Protocol,
    cast,
    overload,
)

from anybatch_client._pipeline_graph import Branch, Component, Graph, Linkable, Part, PipelineError, Step

_logger = logging.getLogger(__name__)
_FIRST_DELAY_SECONDS = 0.5
_LONGEST_DELAY_SECONDS = 30.0


class StepError(Exception):
    """A component failed for one input; the original error is ``__cause__``.

    Parameters
    ----------
    step : str
        Name of the component.
    cause : Exception
        What the component raised.
    """

    def __init__(self, step: str, cause: Exception) -> None:
        super().__init__(f"{step} failed: {type(cause).__name__}: {cause}")
        self.step: str = step


class _AsyncRun[ValueT](Protocol):
    """A component whose ``run`` is awaited."""

    @property
    def run(self) -> Callable[..., Coroutine[object, object, ValueT]]:
        """Get the work of the component.

        Returns
        -------
        Callable[..., Coroutine[object, object, ValueT]]
            The method.
        """
        ...


class _SyncRun[ValueT](Protocol):
    """A component whose ``run`` is a plain method."""

    @property
    def run(self) -> Callable[..., ValueT]:
        """Get the work of the component.

        Returns
        -------
        Callable[..., ValueT]
            The method.
        """
        ...


@dataclass(frozen=True, slots=True)
class Event:
    """What a callback is told about a component.

    Attributes
    ----------
    step : str
        Name of the component.
    input_index : int
        Position of the input in the stream.
    item : int | None
        Position of the element, if the component runs for each one.
    attempt : int
        Number of the attempt, from 1.
    seconds : float
        Time since the component started.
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

    Pass it to a ``Pipeline`` to hear about all components, or to a component to hear about it alone.
    The methods run in the event loop, so they must be quick. An error in one
    is logged and does not stop the pipeline.
    """

    def on_start(self, event: Event) -> None:
        """Hear that a component starts.

        Parameters
        ----------
        event : Event
            The component and the input.
        """

    def on_success(self, event: Event) -> None:
        """Hear that a component is done.

        Parameters
        ----------
        event : Event
            The component and the time it took.
        """

    def on_retry(self, event: Event) -> None:
        """Hear that an attempt failed and another one follows.

        Retries that a client makes by itself, in a component without ``retries``,
        are not reported.

        Parameters
        ----------
        event : Event
            The failed attempt and its error.
        """

    def on_error(self, event: Event) -> None:
        """Hear that a component failed for good.

        Parameters
        ----------
        event : Event
            The component and its error.
        """

    def on_finish(self, outcome: "Outcome") -> None:
        """Hear that an input went through the whole pipeline, or failed.

        Parameters
        ----------
        outcome : Outcome
            Its results.
        """


@dataclass(frozen=True, slots=True)
class Outcome:
    """What became of one input.

    Attributes
    ----------
    index : int
        Position of the input in the stream.
    input : object
        The input itself.
    data : Mapping[str, object]
        The input and the results of components with ``out``, by name.
    error : StepError | None
        Why the input failed, or ``None``.
    seconds : float
        Time it took.
    """

    index: int
    input: object
    data: Mapping[str, object]
    error: StepError | None
    seconds: float
    _results: Mapping[object, object] = field(repr=False)

    @overload
    def __getitem__[ValueT](self, component: _AsyncRun[ValueT]) -> ValueT: ...

    @overload
    def __getitem__[ValueT](self, component: _SyncRun[ValueT]) -> ValueT: ...

    def __getitem__(self, component: _SyncRun[object]) -> object:
        """Get the result of a component.

        Parameters
        ----------
        component : _SyncRun[object]
            A component of the pipeline.

        Returns
        -------
        object
            What its ``run`` returned.

        Raises
        ------
        StepError
            If the input failed.
        KeyError
            If a branch went past the component.
        """
        if self.error is not None:
            raise self.error
        _expect_each(component, False)
        if component not in self._results:
            raise KeyError(f"{component} did not run for this input; get() returns None then.")
        return self._results[component]

    @overload
    def get[ValueT](self, component: _AsyncRun[ValueT]) -> ValueT | None: ...

    @overload
    def get[ValueT](self, component: _SyncRun[ValueT]) -> ValueT | None: ...

    def get(self, component: _SyncRun[object]) -> object:
        """Get the result of a component that a branch may have gone past.

        Parameters
        ----------
        component : _SyncRun[object]
            A component of the pipeline.

        Returns
        -------
        object
            What its ``run`` returned, or ``None`` if it did not run. A failed
            input raises its error instead: ``None`` would hide it.
        """
        return self[component] if self.error or component in self._results else None

    @overload
    def all[ValueT](self, component: _AsyncRun[ValueT]) -> list[ValueT]: ...

    @overload
    def all[ValueT](self, component: _SyncRun[ValueT]) -> list[ValueT]: ...

    def all(self, component: _SyncRun[object]) -> Sequence[object]:
        """Get the results of a component with ``each``.

        A method of its own because a type checker cannot see from ``each``
        that there is a list.

        Parameters
        ----------
        component : _SyncRun[object]
            A component of the pipeline.

        Returns
        -------
        Sequence[object]
            One result for each element, in order; empty if a branch went past
            the component.

        Raises
        ------
        StepError
            If the input failed.
        """
        if self.error is not None:
            raise self.error
        _expect_each(component, True)
        return cast(list[object], self._results.get(component, []))


@dataclass(slots=True)
class _InputRun:
    """State of one input on its way through the pipeline.

    Attributes
    ----------
    index : int
        Position of the input.
    data : dict[str, object]
        Values by name.
    results : dict[object, object]
        Values by component; for a branch, the way it chose.
    finished : dict[Part, asyncio.Event]
        Set when a part is done or passed by.
    limits : Mapping[Component, asyncio.Semaphore]
        Limits of components with ``concurrency``, shared by all inputs.
    """

    index: int
    data: dict[str, object]
    results: dict[object, object]
    finished: dict[Part, asyncio.Event]
    limits: Mapping[Component, asyncio.Semaphore]


class Pipeline:
    """Runs a chain of components for many inputs.

    A component with several arrows waits for all of them. It is passed by
    only if none of the parts before it ran, so branches can meet again.
    Mistakes in the chain are reported here, before anything runs.

    Parameters
    ----------
    chain : Linkable
        Components joined by arrows.
    concurrency : int
        Inputs in work at a time. More of them fill the batches of the
        servers better, but stay in memory.
    callbacks : Sequence[Callback]
        Told about all components.

    Raises
    ------
    PipelineError
        If the chain cannot work; see ``Graph``.
    """

    def __init__(self, chain: Linkable, *, concurrency: int = 32, callbacks: Sequence[Callback] = ()) -> None:
        if concurrency < 1:
            raise PipelineError(f"concurrency must be at least 1, got {concurrency}.")
        self._graph: Graph = Graph(chain)
        self._concurrency: int = concurrency
        self._callbacks: tuple[Callback, ...] = tuple(callbacks)

    def draw(self) -> str:
        """Describe the pipeline as a Mermaid flowchart.

        GitHub and many editors show it as a picture in a ``mermaid`` block.

        Returns
        -------
        str
            Text of the flowchart.
        """
        return self._graph.draw()

    async def run(self, value: object) -> Outcome:
        """Put one input through the pipeline.

        Parameters
        ----------
        value : object
            The input.

        Returns
        -------
        Outcome
            Its results; look at ``error``, as nothing is raised.
        """
        return await self._process(0, value, self._limits())

    async def stream(self, values: Iterable[object]) -> AsyncGenerator[Outcome, None]:
        """Put many inputs through the pipeline at the same time.

        Parameters
        ----------
        values : Iterable[object]
            The inputs; read only as fast as they are processed.

        Yields
        ------
        Outcome
            One for each input, in their order. A failed input has ``error``
            set and does not stop the others.
        """
        limits = self._limits()
        # Finished outcomes wait here for the oldest one, so a slow input can
        # hold up the start of new ones, but memory stays bounded.
        running: deque[asyncio.Task[Outcome]] = deque()
        try:
            for index, value in enumerate(values):
                if len(running) >= self._concurrency:
                    yield await running.popleft()
                running.append(asyncio.create_task(self._process(index, value, limits)))
            while running:
                yield await running.popleft()
        finally:
            for task in running:
                _ = task.cancel()  # False only for a finished task.
            # The results are of no use to anyone; only wait for the end.
            _ = await asyncio.gather(*running, return_exceptions=True)

    async def _process(self, index: int, value: object, limits: Mapping[Component, asyncio.Semaphore]) -> Outcome:
        """Run everything for one input.

        Parameters
        ----------
        index : int
            Position of the input.
        value : object
            The input.
        limits : Mapping[Component, asyncio.Semaphore]
            Limits shared by all inputs.

        Returns
        -------
        Outcome
            The results, or the first error.
        """
        started = time.monotonic()
        run = _InputRun(
            index, {self._graph.input_name: value}, {}, {node: asyncio.Event() for node in self._graph.before}, limits
        )
        error: StepError | None = None
        try:
            async with asyncio.TaskGroup() as group:
                for node in self._graph.before:
                    _ = group.create_task(self._visit(node, run))  # The group waits for it.
        except* StepError as failed:
            error = cast(StepError, _first_error(failed))
        outcome = Outcome(index, value, run.data, error, time.monotonic() - started, run.results)
        for callback in self._callbacks:
            _notify(callback.on_finish, outcome)
        return outcome

    async def _visit(self, node: Part, run: _InputRun) -> None:
        """Wait for the parts before this one, then run it or pass it by.

        Parameters
        ----------
        node : Part
            A component or a branch.
        run : _InputRun
            State of the input.
        """
        before = self._graph.before[node]
        for earlier in before:
            _ = await run.finished[earlier].wait()  # Always true.
        if self._graph.is_reached(node, run.results):
            # Only results of earlier parts: others may or may not be there yet.
            visible = {self._graph.input_name, *(earlier.out for earlier in before if isinstance(earlier, Component))}
            signature, names, _ = self._graph.needs(node)
            arguments = {
                param: run.data[name]
                for param in signature.params
                if (name := names.get(param, param)) in visible and name in run.data
            }
            if isinstance(node, Branch):
                run.results[node] = self._choose(node, arguments, run)
            else:
                run.results[node] = result = await self._execute(self._graph.steps[node], arguments, run)
                if node.out:
                    run.data[node.out] = result
        run.finished[node].set()

    def _choose(self, branch: Branch, arguments: Mapping[str, object], run: _InputRun) -> str:
        """Choose a way for one input.

        Parameters
        ----------
        branch : Branch
            The choice.
        arguments : Mapping[str, object]
            Arguments of its function.
        run : _InputRun
            State of the input.

        Returns
        -------
        str
            Name of the way.

        Raises
        ------
        StepError
            If the function fails or names an unknown way.
        """
        try:
            return branch.pick(arguments)
        except Exception as exc:
            for callback in self._callbacks:
                _notify(callback.on_error, Event(branch.name, run.index, error=exc))
            raise StepError(branch.name, exc) from exc

    async def _execute(self, step: Step, arguments: Mapping[str, object], run: _InputRun) -> object:
        """Run a component for one input and report it.

        Parameters
        ----------
        step : Step
            The component.
        arguments : Mapping[str, object]
            Arguments of ``run``.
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
        started = time.monotonic()
        callbacks = (*self._callbacks, *step.component.callbacks)
        for callback in callbacks:
            _notify(callback.on_start, Event(step.name, run.index))
        try:
            if step.each is None:
                result = await self._attempt(step, arguments, run, None)
            else:
                elements = cast(Iterable[object], arguments[step.each])
                async with asyncio.TaskGroup() as group:
                    tasks = [
                        group.create_task(self._attempt(step, {**arguments, step.each: element}, run, item))
                        for item, element in enumerate(elements)
                    ]
                result = [task.result() for task in tasks]
        except Exception as exc:
            error = _first_error(exc)
            event = Event(step.name, run.index, seconds=time.monotonic() - started, error=error)
            for callback in callbacks:
                _notify(callback.on_error, event)
            raise StepError(step.name, error) from error
        for callback in callbacks:
            _notify(callback.on_success, Event(step.name, run.index, seconds=time.monotonic() - started))
        return result

    async def _attempt(self, step: Step, arguments: Mapping[str, object], run: _InputRun, item: int | None) -> object:
        """Call a component, repeating it after passing errors.

        Parameters
        ----------
        step : Step
            The component.
        arguments : Mapping[str, object]
            Arguments of ``run``.
        run : _InputRun
            State of the input.
        item : int | None
            Position of the element, for a component with ``each``.

        Returns
        -------
        object
            What ``run`` returned.
        """
        component, started = step.component, time.monotonic()
        for attempt in itertools.count():
            try:
                async with run.limits.get(component, nullcontext()):
                    with nullcontext() if component.retries is None else self._own_retries():
                        return await _call(step, arguments)
            except Exception as exc:
                is_worth_it = isinstance(exc, component.retry_on) or self._is_passing(exc)
                if attempt >= (component.retries or 0) or not is_worth_it:
                    raise
                error = exc
            event = Event(step.name, run.index, item, attempt + 1, time.monotonic() - started, error)
            for callback in (*self._callbacks, *component.callbacks):
                _notify(callback.on_retry, event)
            await self._sleep(self._retry_delay(attempt, error))
        raise AssertionError("The loop ends with a result or an error.")

    def _is_passing(self, error: Exception) -> bool:
        """Tell whether a repeat may help; a subclass knows more errors.

        Parameters
        ----------
        error : Exception
            What the component raised.

        Returns
        -------
        bool
            False for a bug, which would fail again.
        """
        return isinstance(error, (TimeoutError, ConnectionError))

    def _retry_delay(self, attempt: int, error: Exception) -> float:
        """Choose how long to wait before a retry.

        Parameters
        ----------
        attempt : int
            Number of retries made so far.
        error : Exception
            What went wrong; a subclass may find a hint of a server in it.

        Returns
        -------
        float
            Seconds, with a random part, so that attempts that failed
            together do not return together.
        """
        return min(_FIRST_DELAY_SECONDS * 2**attempt, _LONGEST_DELAY_SECONDS) * random.uniform(1, 1.5)

    def _own_retries(self) -> AbstractContextManager[object]:
        """Surround each attempt of a component with ``retries``.

        A subclass turns off here the retries of the library that the
        component calls, so that the two do not multiply.

        Returns
        -------
        AbstractContextManager[object]
            Does nothing by default.
        """
        return nullcontext()

    async def _sleep(self, seconds: float) -> None:
        """Wait before a retry; tests replace it.

        Parameters
        ----------
        seconds : float
            How long.
        """
        await asyncio.sleep(seconds)

    def _limits(self) -> dict[Component, asyncio.Semaphore]:
        """Create the limits of a run; a semaphore belongs to one event loop.

        Returns
        -------
        dict[Component, asyncio.Semaphore]
            One for each component with ``concurrency``.
        """
        return {one: asyncio.Semaphore(one.concurrency) for one in self._graph.steps if one.concurrency is not None}


async def _call(step: Step, arguments: Mapping[str, object]) -> object:
    """Call a component once, in a thread if it is not async.

    Parameters
    ----------
    step : Step
        The component.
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
    seconds = step.component.timeout
    limit = asyncio.timeout(seconds)
    try:
        async with limit:
            if inspect.iscoroutinefunction(step.run):
                return await step.run(**arguments)
            return await asyncio.to_thread(step.run, **arguments)
    except TimeoutError as exc:
        if limit.expired():
            raise TimeoutError(f"no result within {seconds:g} s") from exc
        raise


def _expect_each(component: object, is_list: bool) -> None:
    """Refuse to return a list as one result, or the other way round.

    Parameters
    ----------
    component : object
        What the caller asks about.
    is_list : bool
        Whether a list is expected.

    Raises
    ------
    TypeError
        If the component gives the other of the two.
    """
    if isinstance(component, Component) and (component.each is not None) != is_list:
        hint = "has no each, use outcome[...] or get()" if is_list else "has each, use all()"
        raise TypeError(f"{component} {hint}.")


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
