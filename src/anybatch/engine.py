"""Run a model: threads, batchers, admission, and time limits.

The engine is the only thing the server talks to, through :meth:`Engine.infer`.
It uses three kinds of threads::

    event loop     requests, queues, batch composition, Model.run
    model thread   Model.load and every batched method, one batch at a time
    CPU pool       Model.offload

Weights are loaded in the thread that uses them because some runtimes tie
state to it, and a single thread means model code needs no locks.
"""

import asyncio
import os
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from enum import StrEnum
from types import TracebackType
from typing import Generic, Self, cast

import structlog
from pydantic import ValidationError

from anybatch.batcher import BatchConfig, Batcher
from anybatch.context import RequestContext, StageTiming, current_request
from anybatch.errors import EngineStoppedError, InvalidInputError, OverloadedError, RequestTimeoutError
from anybatch.model import InputT, Model, ParamsT, attach_runtime, check_runnable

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
    """Result of one request.

    Attributes
    ----------
    output : object
        What ``Model.run`` returned.
    request_id : str
        Id of the request, the same as in the logs.
    stages : Mapping[str, StageTiming]
        Timings by stage name.
    """

    output: object
    request_id: str
    stages: Mapping[str, StageTiming]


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
        Most unfinished requests; further ones get :class:`OverloadedError`.
        Kept small on purpose: a longer queue adds latency, not throughput.
    timeout_seconds : float
        Time limit of a request, waiting included.
    drain_seconds : float
        How long :meth:`stop` lets unfinished requests complete.
    cpu_workers : int | None
        Threads for ``Model.offload``. By default one per CPU core.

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
    ) -> None:
        check_runnable(model)
        if max_pending < 1:
            raise ValueError(f"max_pending must be at least 1, got {max_pending}.")
        if timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be positive, got {timeout_seconds}.")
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
        self._state: _State = _State.NEW
        self._pending: int = 0
        self._idle: asyncio.Event = asyncio.Event()
        self._batchers: dict[str, Batcher[object, object]] = {}
        self._model_thread: ThreadPoolExecutor | None = None
        self._cpu_pool: ThreadPoolExecutor | None = None

    @property
    def pending(self) -> int:
        """Number of admitted requests that have not finished."""
        return self._pending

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
        self._cpu_pool = ThreadPoolExecutor(max_workers=self._cpu_workers, thread_name_prefix="anybatch-cpu")
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        try:
            await loop.run_in_executor(self._model_thread, self._model.load)
        except BaseException:
            self._shut_down(wait=False)
            raise
        slot = asyncio.Lock()
        for name, method in self._model.stages().items():
            self._batchers[name] = Batcher(
                name,
                self._batch_runner(name),
                config=self._batch_configs.get(name, method.config),
                key=method.key,
                slot=slot,
            )
            self._batchers[name].start()
        self._state = _State.RUNNING
        _logger.info(
            "model_loaded",
            model=type(self._model).__name__,
            task=self._model.task,
            stages=list(self._batchers),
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
        self._shut_down(wait=is_drained)
        _logger.info("engine_stopped", drained=is_drained)

    async def infer(
        self,
        item: InputT,
        params: Mapping[str, object] | None = None,
        *,
        request_id: str | None = None,
    ) -> InferenceResult:
        """Run one request through the model.

        Cancelling the call drops the request's items that have not started.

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

        Raises
        ------
        InvalidInputError
            If a parameter is unknown or invalid, or the model rejects the input.
        OverloadedError
            If ``max_pending`` requests are already unfinished.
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
        if self._pending >= self._max_pending:
            raise OverloadedError(f"{self._pending} requests are already in progress; retry later.")
        request = RequestContext(request_id or f"{self._model.task}-{uuid.uuid4().hex}")
        self._pending += 1
        token = current_request.set(request)
        limit = asyncio.timeout(self._timeout_seconds)
        try:
            async with limit:
                output = await self._model.run(item, validated)
        except TimeoutError as exc:
            # The model may raise its own TimeoutError; that one is not ours.
            if not limit.expired():
                raise
            raise RequestTimeoutError(f"The request exceeded {self._timeout_seconds:g} s.") from exc
        finally:
            current_request.reset(token)
            self._pending -= 1
            if not self._pending:
                self._idle.set()
        return InferenceResult(output=output, request_id=request.request_id, stages=request.stages)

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
        return await asyncio.get_running_loop().run_in_executor(self._cpu_pool, lambda: context.run(func))

    # --- internals ---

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
            problems = "; ".join(
                f"{'.'.join(map(str, error['loc'])) or 'parameters'}: {error['msg']}" for error in exc.errors()
            )
            raise InvalidInputError(f"Invalid parameters: {problems}") from exc
        # params_type comes from the same class argument as ParamsT.
        return cast(ParamsT, validated)

    def _batch_runner(self, stage: str) -> Callable[[list[object]], "asyncio.Future[list[object]]"]:
        """Build the function that runs a stage's batch in the model thread.

        Parameters
        ----------
        stage : str
            Name of a batched method.

        Returns
        -------
        Callable[[list[object]], asyncio.Future[list[object]]]
            Takes a batch, returns a future with one output per item.
        """
        direct = getattr(self._model, stage).direct

        def run_batch(batch: list[object]) -> "asyncio.Future[list[object]]":
            """Hand a batch to the model thread.

            Parameters
            ----------
            batch : list[object]
                Items to run together.

            Returns
            -------
            asyncio.Future[list[object]]
                Outputs of the batched method.
            """
            return asyncio.get_running_loop().run_in_executor(self._model_thread, direct, batch)

        return run_batch

    def _shut_down(self, *, wait: bool) -> None:
        """Release the threads and the model.

        Parameters
        ----------
        wait : bool
            Whether to join the threads. Only safe when they are idle: a stuck
            batch would block the event loop.
        """
        self._state = _State.STOPPED
        for pool in (self._model_thread, self._cpu_pool):
            if pool is not None:
                pool.shutdown(wait=wait, cancel_futures=True)
        self._model_thread = None
        self._cpu_pool = None
        attach_runtime(self._model, None)
