"""Run a model: threads, batchers, admission, and time limits.

The engine is the only thing the server talks to, through :meth:`Engine.infer`.
It uses these threads::

    event loop     requests, queues, batch composition, Model.run
    model thread   Model.load and every batched method, one batch at a time
    result thread  waiting for a GPU, for stages that leave it to the engine
    CPU pool       decoding of inputs, Model.offload

Weights are loaded in the thread that uses them because some runtimes tie
state to it, and a single thread means model code needs no locks.
"""

import asyncio
import os
import uuid
from collections.abc import Awaitable, Callable, Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from enum import StrEnum
from types import TracebackType
from typing import Generic, Self, cast

import numpy as np
import numpy.typing as npt
import structlog
from pydantic import ValidationError

from anybatch.batcher import BatchConfig, Batcher, BatchReport, ModelSlot, Outcome
from anybatch.context import RequestContext, StageTiming, Step, current_request
from anybatch.errors import EngineStoppedError, InvalidInputError, OverloadedError, RequestTimeoutError
from anybatch.inputs import InputParser, Regions, box_area, build_parser, cut, describe_problems, snap_box
from anybatch.model import (
    Deferred,
    InputT,
    LimitsTokens,
    Model,
    ParamsT,
    PreparesAhead,
    ShrinksImages,
    Stage,
    attach_runtime,
    check_runnable,
)
from anybatch.remote import RemoteModel, connect

# Parts of one image that are cut out at a time may have this many pixels, or as
# many as the image if it is larger. Parts that do not overlap always fit.
_REGION_PIXELS = 12_000_000

_logger = structlog.get_logger(__name__)


class _State(StrEnum):
    """Life of an engine; it only moves forward."""

    NEW = "not started"
    LOADING = "loading its model"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass(frozen=True, slots=True)
class InferenceResult:
    """Result of one input.

    Attributes
    ----------
    output : object
        What ``Model.run`` returned.
    request_id : str
        Id of the request, the same as in the logs.
    stages : Mapping[str, StageTiming]
        Timings by stage name.
    tokens : int | None
        Tokens the model read, or ``None`` if it does not count them.
    """

    output: object
    request_id: str
    stages: Mapping[str, StageTiming]
    tokens: int | None = None


class Engine(Generic[InputT, ParamsT]):
    """Serve one model to concurrent callers on one event loop.

    Use it as an async context manager, or call :meth:`start` and
    :meth:`stop`. A stopped engine cannot be started again.

    Parameters
    ----------
    model : Model[InputT, ParamsT]
        Model to run; it belongs to this engine until the engine stops.
    batch_configs : Mapping[str, BatchConfig] | None
        Limits that replace the ones in ``@batched``, by stage name.
    max_pending : int
        Most unfinished inputs; further ones get :class:`OverloadedError`.
        Kept small on purpose: a longer queue adds latency, not throughput.
    timeout_seconds : float
        Time limit of a request, waiting included.
    drain_seconds : float
        How long :meth:`stop` lets unfinished requests complete.
    cpu_workers : int | None
        Threads for decoding and ``Model.offload``. By default one per core.
    max_decoded : int | None
        Most decoded inputs in memory; the rest wait encoded. A 12-megapixel
        photo takes 36 MB decoded. By default 64, or two full batches if that
        is more. Background requests may hold up to `background_limit` more.
    background_limit : int | None
        Most background inputs to compute at a time, and so in one batch. By
        default two full batches, which is the fastest for them; fewer make
        other requests wait less. Never more than `max_decoded`.
    prepare_ahead : bool | None
        Prepare the next batch while the GPU computes the current one. By
        default the model decides: on where measurements showed a gain. Has no
        effect on models that cannot do it and on a CPU.
    on_batch : Callable[[BatchReport], None] | None
        Called on the event loop after every batch, for metrics.

    Raises
    ------
    TypeError
        If the model has no task or nothing to run.
    ValueError
        If a limit is out of range or `batch_configs` names an unknown stage.

    Examples
    --------
    >>> from anybatch import Model, batched
    >>> class Doubler(Model):
    ...     task = "predict"
    ...
    ...     @batched()
    ...     def forward(self, batch: list[int]) -> list[int]:
    ...         return [2 * item for item in batch]
    >>> async def main() -> list[object]:
    ...     async with Engine(Doubler()) as engine:
    ...         results = await asyncio.gather(*(engine.infer(n) for n in range(4)))
    ...     return [result.output for result in results]
    >>> asyncio.run(main())
    [0, 2, 4, 6]
    """

    def __init__(
        self,
        model: Model[InputT, ParamsT],
        *,
        batch_configs: Mapping[str, BatchConfig] | None = None,
        max_pending: int = 256,
        timeout_seconds: float = 60.0,
        drain_seconds: float = 30.0,
        cpu_workers: int | None = None,
        max_decoded: int | None = None,
        background_limit: int | None = None,
        prepare_ahead: bool | None = None,
        on_batch: Callable[[BatchReport], None] | None = None,
    ) -> None:
        check_runnable(model)
        if max_pending < 1:
            raise ValueError(f"max_pending must be at least 1, got {max_pending}.")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}.")
        if background_limit is not None and background_limit < 1:
            raise ValueError(f"background_limit must be at least 1, got {background_limit}.")
        overrides = dict(batch_configs or {})
        unknown = overrides.keys() - model.stages().keys()
        if unknown:
            raise ValueError(f"Unknown stages {sorted(unknown)}; the model has {sorted(model.stages())}.")
        self._model: Model[InputT, ParamsT] = model
        self._batch_configs: dict[str, BatchConfig] = overrides
        self._max_pending: int = max_pending
        self._timeout_seconds: float = timeout_seconds
        self._drain_seconds: float = drain_seconds
        self._cpu_workers: int = cpu_workers or os.cpu_count() or 1
        self._on_batch: Callable[[BatchReport], None] | None = on_batch
        self._prepares_ahead: bool = isinstance(model, PreparesAhead) and model.set_prepare_ahead(prepare_ahead)
        if prepare_ahead and not self._prepares_ahead:
            _logger.warning(
                "prepare_ahead_ignored",
                model=type(model).__name__,
                hint="Only yolo, timm, embeddings, rerank, and transformers can do it, in PyTorch on an NVIDIA GPU.",
            )
        least_scale = model.least_image_scale if isinstance(model, ShrinksImages) else None
        self._parser = build_parser(model.input_type, least_scale=least_scale)
        largest_batch = max((self._config(name).max_batch_size for name in model.stages()), default=1)
        decoded_limit = max_decoded or max(64, 2 * largest_batch)
        self._background_limit: int = min(decoded_limit, background_limit or 2 * largest_batch)
        self._decode_slots: asyncio.Semaphore = asyncio.Semaphore(decoded_limit)
        # Background requests wait long for the model and would keep the slots
        # of the others, so they have slots of their own, and leave a CPU
        # thread free.
        self._background_decode_slots: asyncio.Semaphore = asyncio.Semaphore(self._background_limit)
        self._background_cpu_slots: asyncio.Semaphore = asyncio.Semaphore(max(1, self._cpu_workers - 1))
        self._state: _State = _State.NEW
        self._pending: int = 0
        self._requests: set[RequestContext] = set()
        self._idle: asyncio.Event = asyncio.Event()
        self._batchers: dict[str, Batcher[object, object]] = {}
        self._remotes: Sequence[RemoteModel[object]] = ()
        self._model_thread: ThreadPoolExecutor | None = None
        self._result_thread: ThreadPoolExecutor | None = None
        self._cpu_pool: ThreadPoolExecutor | None = None

    @property
    def pending(self) -> int:
        """Number of admitted inputs that have not finished."""
        return self._pending

    @property
    def background_limit(self) -> int:
        """Most background inputs computed at a time; more would only wait."""
        return self._background_limit

    @property
    def prepares_ahead(self) -> bool:
        """Whether a batch is prepared while the GPU computes another one."""
        return self._prepares_ahead

    @property
    def model(self) -> Model[InputT, ParamsT]:
        """The model this engine runs."""
        return self._model

    @property
    def parser(self) -> InputParser:
        """How the model's inputs are read."""
        return self._parser

    @property
    def is_running(self) -> bool:
        """Whether the engine accepts requests."""
        return self._state is _State.RUNNING

    @property
    def waiting_requests(self) -> int:
        """Number of admitted requests none of whose items has reached the model.

        Background requests are not counted, here and in
        :attr:`running_requests`.
        """
        return sum(not request.has_reached_model for request in self._requests)

    @property
    def running_requests(self) -> int:
        """Number of admitted requests whose first batch has started."""
        return len(self._requests) - self.waiting_requests

    async def __aenter__(self) -> Self:
        """Start the engine.

        Returns
        -------
        Self
            The running engine.
        """
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Stop the engine, whether or not the block failed.

        Parameters
        ----------
        exc_type : type[BaseException] | None
            Type of the exception that left the block, if any.
        exc : BaseException | None
            The exception itself.
        traceback : TracebackType | None
            Its traceback.
        """
        await self.stop()

    async def start(self) -> None:
        """Load the model and begin accepting requests.

        Raises
        ------
        RuntimeError
            If the engine was started before, or another one runs the model.
        Exception
            Whatever ``Model.load`` raises; the engine is then stopped.
        """
        if self._state is not _State.NEW:
            raise RuntimeError(f"Cannot start an engine that is {self._state}; create a new one.")
        attach_runtime(self._model, self)
        self._state = _State.LOADING
        self._model_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="anybatch-model")
        self._result_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="anybatch-result")
        self._cpu_pool = ThreadPoolExecutor(max_workers=self._cpu_workers, thread_name_prefix="anybatch-cpu")
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        try:
            await loop.run_in_executor(self._model_thread, self._parser.prepare)
            await loop.run_in_executor(self._model_thread, self._model.load)
            self._remotes = connect(self._model)
        except BaseException:
            await self._disconnect()
            self._shut_down(wait=False)
            raise
        slot = ModelSlot()
        max_batch_tokens = self._model.max_batch_tokens() if isinstance(self._model, LimitsTokens) else None
        for name, method in self._model.stages().items():
            self._batchers[name] = Batcher(
                name,
                self._batch_runner(name),
                config=self._config(name),
                key=method.key,
                slot=slot,
                max_tokens=max_batch_tokens,
                on_batch=self._on_batch,
            )
            self._batchers[name].start()
        self._state = _State.RUNNING
        _logger.info(
            "model_loaded",
            model=type(self._model).__name__,
            task=self._model.task,
            stages=list(self._batchers),
            max_batch_size={name: self._config(name).max_batch_size for name in self._batchers},
            max_batch_tokens=max_batch_tokens,
            prepare_ahead=self._prepares_ahead,
            load_seconds=round(loop.time() - started_at, 3),
        )

    async def stop(self) -> None:
        """Refuse new requests, let running ones finish, and free the threads.

        Requests still unfinished after ``drain_seconds`` fail with
        :class:`EngineStoppedError`. A batch already running cannot be
        interrupted; its thread ends when the batch does. Safe to call twice.
        """
        if self._state is not _State.RUNNING:
            return
        self._state = _State.STOPPING
        is_drained = True
        if self._pending:
            self._idle.clear()
            try:
                async with asyncio.timeout(self._drain_seconds):
                    _ = await self._idle.wait()
            except TimeoutError:
                is_drained = False
                _logger.warning("drain_timeout", unfinished_requests=self._pending)
        for batcher in self._batchers.values():
            await batcher.close()
        await self._disconnect()
        self._shut_down(wait=is_drained)
        _logger.info("engine_stopped", drained=is_drained)

    async def infer(
        self,
        item: InputT,
        params: Mapping[str, object] | None = None,
        *,
        request_id: str | None = None,
    ) -> InferenceResult:
        """Run one input through the model.

        A shortcut for :meth:`infer_many`, which describes the errors.

        Parameters
        ----------
        item : InputT
            One input for ``Model.run``.
        params : Mapping[str, object] | None
            Request parameters, validated against ``Model.params_type``.
            ``None`` means all defaults.
        request_id : str | None
            Id for logs; generated when missing.

        Returns
        -------
        InferenceResult
            The model's output with timings.
        """
        request = self.new_request(request_id)
        (output,) = await self.infer_many([item], params, request=request)
        return InferenceResult(
            output=output, request_id=request.request_id, stages=request.stages, tokens=request.tokens
        )

    def new_request(self, request_id: str | None = None, *, is_background: bool = False) -> RequestContext:
        """Create the record that collects a request's timings.

        Parameters
        ----------
        request_id : str | None
            Id for logs; generated when missing.
        is_background : bool
            Whether other requests go first. ``max_pending`` and
            ``timeout_seconds`` do not apply to such a request, so the caller
            has to limit how many it submits; see :attr:`background_limit`.

        Returns
        -------
        RequestContext
            Pass it to :meth:`infer_many` and read it afterwards, even when
            the request failed.
        """
        return RequestContext(request_id or f"{self._model.task}-{uuid.uuid4().hex}", is_background=is_background)

    async def infer_many(
        self,
        inputs: Sequence[object],
        params: Mapping[str, object] | None = None,
        *,
        request: RequestContext | None = None,
    ) -> list[object]:
        """Run the inputs of one request, which succeed or fail together.

        Cancelling the call drops the items that have not started.

        Parameters
        ----------
        inputs : Sequence[object]
            Raw inputs as a client sent them, such as the bytes of an image
            file, or ready values of the model's input type. For parts of one
            image, a single :class:`~anybatch.inputs.Regions`.
        params : Mapping[str, object] | None
            Request parameters, shared by all inputs.
        request : RequestContext | None
            Record from :meth:`new_request`; created when missing.

        Returns
        -------
        list[object]
            Outputs of ``Model.run`` in the order of `inputs`; one for each
            part of ``Regions``.

        Raises
        ------
        InvalidInputError
            If there are more inputs than ``max_pending``, a parameter is
            unknown or invalid, or an input is rejected.
        OverloadedError
            If the inputs do not fit under ``max_pending`` now.
        RequestTimeoutError
            If the request takes longer than ``timeout_seconds``.
        EngineStoppedError
            If the engine is not running, or stops before the request finishes.
        StageError
            If a batched method fails on the request's items.
        """
        if self._state is not _State.RUNNING:
            raise EngineStoppedError(f"The engine is {self._state}.")
        validated = self._validate(params)
        if not inputs:
            return []
        request = request or self.new_request()
        if request.is_background:
            return await self._run_in_background(inputs, validated, request)
        count = count_inputs(inputs)
        if count > self._max_pending:
            raise InvalidInputError(f"A request may have at most {self._max_pending} inputs, got {count}.")
        if self._pending + count > self._max_pending:
            raise OverloadedError(f"{self._pending} inputs are already in progress; retry later.")
        self._pending += count
        self._requests.add(request)
        token = current_request.set(request)
        limit = asyncio.timeout(self._timeout_seconds)
        try:
            async with limit:
                return await self._run_all(inputs, validated, request)
        except TimeoutError as exc:
            # The model may raise its own TimeoutError; that one is not ours.
            if not limit.expired():
                raise
            raise RequestTimeoutError(f"The request exceeded {self._timeout_seconds:g} s.") from exc
        finally:
            current_request.reset(token)
            self._requests.discard(request)
            self._pending -= count
            if not self._pending:
                self._idle.set()

    # --- services for the model, see ModelRuntime ---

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
        return self._batchers[stage]

    async def offload[T](self, func: Callable[[], T]) -> T:
        """Run a function in the CPU thread pool.

        Parameters
        ----------
        func : Callable[[], T]
            Function to run. It sees the caller's context variables, so its
            log lines carry the request's fields.

        Returns
        -------
        T
            Its result.

        Raises
        ------
        EngineStoppedError
            If the engine has already freed its threads.
        """
        if self._cpu_pool is None:
            raise EngineStoppedError("The engine is stopped.")
        context = copy_context()
        loop = asyncio.get_running_loop()
        request = current_request.get()
        if request is None or not request.is_background:
            return await loop.run_in_executor(self._cpu_pool, lambda: context.run(_contain, func))
        async with self._background_cpu_slots:
            if self._cpu_pool is None:
                raise EngineStoppedError("The engine is stopped.")
            return await loop.run_in_executor(self._cpu_pool, lambda: context.run(_contain, func))

    # --- internals ---

    def _config(self, stage: str) -> BatchConfig:
        """Return the limits in effect for a stage.

        Parameters
        ----------
        stage : str
            Name of a batched method.

        Returns
        -------
        BatchConfig
            The override passed to the engine, or the method's own limits.
        """
        return self._batch_configs.get(stage) or self._model.stages()[stage].config

    async def _run_in_background(
        self, inputs: Sequence[object], params: ParamsT, request: RequestContext
    ) -> list[object]:
        """Run a request outside the limits meant for clients that wait.

        Parameters
        ----------
        inputs : Sequence[object]
            Raw inputs.
        params : ParamsT
            Validated parameters.
        request : RequestContext
            Record of the request.

        Returns
        -------
        list[object]
            Outputs in the order of `inputs`.
        """
        token = current_request.set(request)
        try:
            return await self._run_all(inputs, params, request)
        finally:
            current_request.reset(token)

    async def _run_all(self, inputs: Sequence[object], params: ParamsT, request: RequestContext) -> list[object]:
        """Run every input of a request concurrently.

        Parameters
        ----------
        inputs : Sequence[object]
            Raw inputs.
        params : ParamsT
            Validated parameters.
        request : RequestContext
            Record of the request.

        Returns
        -------
        list[object]
            Outputs in the order of `inputs`.
        """
        if len(inputs) == 1:
            if isinstance(inputs[0], Regions):
                return await self._run_regions(inputs[0], params, request)
            return [await self._run_one(inputs[0], params, request)]
        return await self._run_together([self._run_one(item, params, request) for item in inputs], "input")

    async def _run_together(
        self, runs: Sequence[Coroutine[object, object, object]], name: str, first: int = 0
    ) -> list[object]:
        """Wait for parts of a request; if one fails, stop the others.

        Parameters
        ----------
        runs : Sequence[Coroutine[object, object, object]]
            The parts.
        name : str
            What to call them in the message about a wrong one.
        first : int
            Number of the first of them in the request.

        Returns
        -------
        list[object]
            Their outputs, in order.
        """
        tasks = [asyncio.create_task(run) for run in runs]
        try:
            _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for index, task in enumerate(tasks):
                if not task.done() or not (error := task.exception()):
                    continue
                if isinstance(error, InvalidInputError):
                    raise InvalidInputError(f"{name}[{first + index}]: {error}") from error
                raise error
            return [task.result() for task in tasks]
        finally:
            # After a failure, a timeout, or a disconnect the others are of no
            # use. Wait for them, so that nothing outlives the request.
            for task in tasks:
                _ = task.cancel()
            _ = await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_one(self, raw: object, params: ParamsT, request: RequestContext) -> object:
        """Read one input and pass it to the model.

        Parameters
        ----------
        raw : object
            Raw input.
        params : ParamsT
            Validated parameters.
        request : RequestContext
            Record of the request.

        Returns
        -------
        object
            Output of ``Model.run``.
        """
        if not self._parser.is_heavy:
            return await self._run_model(self._parser.parse(raw), params)
        # The slot is held until the model is done, because that is how long
        # the decoded input stays in memory.
        async with self._background_decode_slots if request.is_background else self._decode_slots:
            loop = asyncio.get_running_loop()
            started_at = loop.time()
            item = await self.offload(lambda: self._parser.parse(raw))
            ended_at = loop.time()
            request.decode_seconds += ended_at - started_at
            if request.steps is not None:
                request.steps.append(Step("decode", started_at, ended_at))
            return await self._run_model(item, params)

    async def _run_regions(self, regions: Regions, params: ParamsT, request: RequestContext) -> list[object]:
        """Decode an image once and pass parts of it to the model.

        Parameters
        ----------
        regions : Regions
            The image and the boxes.
        params : ParamsT
            Validated parameters.
        request : RequestContext
            Record of the request.

        Returns
        -------
        list[object]
            Outputs in the order of the boxes.

        Raises
        ------
        InvalidInputError
            If the model does not take images, or a box is wrong.
        """
        decode = self._parser.decode_whole
        if decode is None:
            raise InvalidInputError("This model does not take images, so it has no regions.")
        # One slot for all parts: together they take about as much memory as the image.
        async with self._background_decode_slots if request.is_background else self._decode_slots:
            loop = asyncio.get_running_loop()
            started_at = loop.time()
            pixels = cast(npt.NDArray[np.uint8], await self.offload(lambda: decode(regions.image)))
            ended_at = loop.time()
            request.decode_seconds += ended_at - started_at
            if request.steps is not None:
                request.steps.append(Step("decode", started_at, ended_at))
            boxes: list[tuple[int, int, int, int]] = []
            for index, box in enumerate(regions.boxes):
                try:
                    boxes.append(snap_box(box, pixels.shape[0], pixels.shape[1]))
                except ValueError as exc:
                    raise InvalidInputError(f"regions[{index}]: {exc}") from exc
            outputs: list[object] = []
            for group in _split_by_area(boxes, max(_REGION_PIXELS, pixels.shape[0] * pixels.shape[1])):
                parts = await self.offload(lambda group=group: [self._parser.parse(cut(pixels, box)) for box in group])
                runs = [self._run_model(part, params) for part in parts]
                outputs += await self._run_together(runs, "regions", first=len(outputs))
            return outputs

    async def _run_model(self, item: object, params: ParamsT) -> object:
        """Call ``Model.run`` and keep its crashes to this request; see :func:`_contain`.

        Parameters
        ----------
        item : object
            Input of the model's input type.
        params : ParamsT
            Validated parameters.

        Returns
        -------
        object
            Its output.

        Raises
        ------
        RuntimeError
            Instead of an exception that is not an ``Exception``.
        """
        try:
            return await self._model.run(cast(InputT, item), params)
        except (Exception, asyncio.CancelledError, KeyboardInterrupt, GeneratorExit):
            # The last three come from outside the model.
            raise
        except BaseException as exc:
            raise RuntimeError(f"The model raised {type(exc).__name__}.") from exc

    def _validate(self, params: Mapping[str, object] | None) -> ParamsT:
        """Check request parameters against the model's parameter class.

        Parameters
        ----------
        params : Mapping[str, object] | None
            Raw parameters.

        Returns
        -------
        ParamsT
            Validated parameters.

        Raises
        ------
        InvalidInputError
            If they do not fit. The message names the fields but does not
            repeat their values.
        """
        try:
            validated = self._model.params_type.model_validate(dict(params or {}))
        except ValidationError as exc:
            raise InvalidInputError(f"Invalid parameters: {describe_problems(exc)}") from exc
        # params_type comes from the same class argument as ParamsT, or ParamsT is Any.
        return cast(ParamsT, validated)

    def _batch_runner(self, stage: str) -> Callable[[list[object]], Awaitable[Outcome[object]]]:
        """Build the function that runs a stage's batch in the model thread.

        Parameters
        ----------
        stage : str
            Name of a batched method.

        Returns
        -------
        Callable[[list[object]], Awaitable[Outcome[object]]]
            Takes a batch; see :class:`Batcher`.
        """
        start = cast(Stage[object, object], getattr(self._model, stage)).start
        loop = asyncio.get_running_loop()
        model_thread, result_thread = self._model_thread, self._result_thread
        assert model_thread is not None and result_thread is not None, "start() creates them first"

        def run(batch: list[object]) -> Outcome[object]:
            """Run a batch, or start it and let the result thread wait for it.

            Parameters
            ----------
            batch : list[object]
                Items to run together.

            Returns
            -------
            Outcome[object]
                Outputs of the batched method, or a function to await for them.
            """
            outputs = _contain(lambda: start(batch))
            if not isinstance(outputs, Deferred):
                return outputs
            # Submitted here rather than on the event loop, which may be busy.
            finish = outputs.finish
            future = result_thread.submit(_contain, lambda: list(finish()))
            return lambda: asyncio.wrap_future(future, loop=loop)

        return lambda batch: loop.run_in_executor(model_thread, run, batch)

    async def _disconnect(self) -> None:
        """Close the connections to other servers."""
        remotes, self._remotes = self._remotes, ()
        for remote in remotes:
            await remote.close()

    def _shut_down(self, *, wait: bool) -> None:
        """Release the threads and the model.

        Parameters
        ----------
        wait : bool
            Whether to join the threads. Only safe when they are idle: a stuck
            batch would block the event loop.
        """
        self._state = _State.STOPPED
        for pool in (self._model_thread, self._result_thread, self._cpu_pool):
            if pool is not None:
                pool.shutdown(wait=wait, cancel_futures=True)
        self._model_thread = None
        self._result_thread = None
        self._cpu_pool = None
        attach_runtime(self._model, None)


def count_inputs(inputs: Sequence[object]) -> int:
    """Count the inputs the model will see.

    Parameters
    ----------
    inputs : Sequence[object]
        Raw inputs.

    Returns
    -------
    int
        Their number, with each part of an image as an input of its own.
    """
    return sum(len(item.boxes) if isinstance(item, Regions) else 1 for item in inputs)


def _split_by_area(boxes: Sequence[tuple[int, int, int, int]], limit: int) -> list[list[tuple[int, int, int, int]]]:
    """Split boxes into groups, so that copies of overlapping ones do not fill the memory.

    Parameters
    ----------
    boxes : Sequence[tuple[int, int, int, int]]
        Boxes inside of one image.
    limit : int
        Most pixels in a group; a larger box is alone in its group.

    Returns
    -------
    list[list[tuple[int, int, int, int]]]
        Groups in the order of `boxes`.
    """
    groups: list[list[tuple[int, int, int, int]]] = []
    filled = limit
    for box in boxes:
        if not groups or filled + box_area(box) > limit:
            groups.append([])
            filled = 0
        groups[-1].append(box)
        filled += box_area(box)
    return groups


def _contain[T](func: Callable[[], T]) -> T:
    """Run code of the model in a thread and make its crashes ordinary errors.

    A panic in a library written in Rust, such as tokenizers, or ``sys.exit()``
    is not an ``Exception``. It would pass every handler and end the task that
    forms batches, and later requests would wait for nothing.

    Parameters
    ----------
    func : Callable[[], T]
        Function to run.

    Returns
    -------
    T
        Its result.

    Raises
    ------
    RuntimeError
        Instead of an exception that is not an ``Exception``.
    """
    try:
        return func()
    except Exception:
        raise
    except BaseException as exc:
        raise RuntimeError(f"The model raised {type(exc).__name__}.") from exc
