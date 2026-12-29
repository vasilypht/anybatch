"""What the HTTP API needs from a model, wherever the model runs.

::

    one process        app ──> LocalBackend ──> Engine

    several            app ──> RemoteBackend ──socket──> BackendHost ──> LocalBackend ──> Engine
                       app ──> RemoteBackend ──socket──> BackendHost ──┘

The API and its tests are the same in both cases. Results leave a backend as
JSON: their classes may exist only in the process of the model.
"""

import asyncio
import socket
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, Protocol, cast

from prometheus_client import Metric

from anybatch.config import ServerConfig
from anybatch.context import RequestContext
from anybatch.engine import Engine
from anybatch.inputs import InputFormat
from anybatch.model import InputT, ParamsT
from anybatch.server.channel import Channel, Failure, Handler
from anybatch.server.entries import data_entry, encode_json, entry_head
from anybatch.server.jobs import Job, JobRunner, JobStore, Pace, error_entry
from anybatch.server.metrics import ServerMetrics, render_metrics
from anybatch.server.requests import REGIONS_FIELD, RESERVED_FIELDS

# An API server answers in milliseconds unless it hangs.
_METRICS_SECONDS = 5.0


class JobService(Protocol):
    """Background jobs, as :class:`anybatch.server.jobs.JobRunner` describes them."""

    async def submit(
        self, job_id: str, client: str | None, inputs: Sequence[object], params: Mapping[str, object]
    ) -> Job:
        """Accept a job.

        Parameters
        ----------
        job_id : str
            New id.
        client : str | None
            Who may see the job.
        inputs : Sequence[object]
            Raw inputs; at least one.
        params : Mapping[str, object]
            Request parameters.

        Returns
        -------
        Job
            The job, queued.
        """
        ...

    async def find(self, job_id: str, client: str | None) -> Job | None:
        """Look up a job on behalf of a client.

        Parameters
        ----------
        job_id : str
            Id from the client.
        client : str | None
            Who asks.

        Returns
        -------
        Job | None
            ``None`` also for the job of another client.
        """
        ...

    async def results(self, job: Job) -> list[bytes]:
        """Read the results of a job.

        Parameters
        ----------
        job : Job
            A job from :meth:`find`.

        Returns
        -------
        list[bytes]
            JSON entries in the order of the inputs.
        """
        ...

    async def cancel(self, job: Job) -> Job | None:
        """Cancel a job; a finished one stays as it is.

        Parameters
        ----------
        job : Job
            A job from :meth:`find`.

        Returns
        -------
        Job | None
            The new state; ``None`` if the job has just expired.
        """
        ...


class Backend(Protocol):
    """A model that the HTTP API can call."""

    @property
    def task(self) -> str:
        """Task of the model, which names the endpoint."""
        ...

    @property
    def input_format(self) -> InputFormat:
        """How the model's inputs look in a request."""
        ...

    @property
    def metrics(self) -> ServerMetrics:
        """Metrics that the HTTP API updates."""
        ...

    @property
    def jobs(self) -> JobService | None:
        """Background jobs; ``None`` if they are off."""
        ...

    @property
    def is_running(self) -> bool:
        """Whether requests are accepted."""
        ...

    def params_schema(self) -> Mapping[str, object]:
        """Describe the parameters of the model.

        Returns
        -------
        Mapping[str, object]
            JSON schema whose references fit an OpenAPI document.
        """
        ...

    async def start(self) -> None:
        """Get ready for requests."""
        ...

    async def stop(self) -> None:
        """Release everything; unfinished requests may end first."""
        ...

    async def infer(
        self, inputs: Sequence[object], params: Mapping[str, object], request: RequestContext
    ) -> list[bytes]:
        """Run the inputs of one request; see ``Engine.infer_many``.

        Parameters
        ----------
        inputs : Sequence[object]
            Raw inputs.
        params : Mapping[str, object]
            Request parameters.
        request : RequestContext
            Record that receives the timings, also when the request fails.

        Returns
        -------
        list[bytes]
            JSON entries of the ``data`` list, in the order of `inputs`.
        """
        ...

    async def render_metrics(self) -> bytes:
        """Write the metrics of the whole server.

        Returns
        -------
        bytes
            Prometheus text format.
        """
        ...


class LocalBackend(Generic[InputT, ParamsT]):
    """The engine of this process.

    Parameters
    ----------
    engine : Engine[InputT, ParamsT]
        Engine that is not started yet.
    metrics : ServerMetrics
        Metrics to serve. Pass ``metrics.record_batch`` to the engine as
        ``on_batch`` to have batches counted.
    job_store : JobStore | None
        Where background jobs are kept; closed when the backend stops.
        ``None`` turns them off.
    jobs_per_minute : float | None
        Most inputs of background jobs to start per minute; ``None`` for no
        limit.

    Raises
    ------
    TypeError
        If the model has a parameter that the API reserves, such as ``input``.
    """

    def __init__(
        self,
        engine: Engine[InputT, ParamsT],
        metrics: ServerMetrics,
        job_store: JobStore | None = None,
        *,
        jobs_per_minute: float | None = None,
    ) -> None:
        params_type = engine.model.params_type
        reserved = RESERVED_FIELDS | ({REGIONS_FIELD} if engine.parser.format.takes_regions else set())
        clash = reserved & params_type.model_fields.keys()
        if clash:
            raise TypeError(f"{params_type.__name__} uses names reserved by the API: {sorted(clash)}.")
        self._engine: Engine[InputT, ParamsT] = engine
        self._metrics: ServerMetrics = metrics
        metrics.running.set_function(lambda: engine.running_requests)
        metrics.waiting.set_function(lambda: engine.waiting_requests)
        task = engine.model.task
        self._jobs: JobRunner[InputT, ParamsT] | None = None
        if job_store is not None:
            self._jobs = JobRunner(
                engine,
                job_store,
                metrics,
                encode=lambda index, output: encode_json(data_entry(index, task, output)),
                encode_error=lambda index, status, message: error_entry(entry_head(index, task), status, message),
                pace=None if jobs_per_minute is None else Pace(jobs_per_minute),
            )

    @property
    def task(self) -> str:
        """Task of the model, which names the endpoint."""
        return self._engine.model.task

    @property
    def prepares_ahead(self) -> bool:
        """Whether a batch is prepared while the GPU computes another one."""
        return self._engine.prepares_ahead

    @property
    def input_format(self) -> InputFormat:
        """How the model's inputs look in a request."""
        return self._engine.parser.format

    @property
    def metrics(self) -> ServerMetrics:
        """Metrics that the HTTP API updates."""
        return self._metrics

    @property
    def jobs(self) -> JobService | None:
        """Background jobs; ``None`` if they are off."""
        return self._jobs

    @property
    def is_running(self) -> bool:
        """Whether the engine accepts requests."""
        return self._engine.is_running

    def params_schema(self) -> Mapping[str, object]:
        """Describe the parameters of the model.

        Returns
        -------
        Mapping[str, object]
            JSON schema whose references fit an OpenAPI document.
        """
        return self._engine.model.params_type.model_json_schema(ref_template="#/components/schemas/{model}")

    async def start(self) -> None:
        """Load the model and continue stored jobs."""
        await self._engine.start()
        if self._jobs is not None:
            try:
                await self._jobs.start()
            except BaseException:
                await self._engine.stop()
                raise

    async def stop(self) -> None:
        """Stop the jobs, then let the engine finish its requests."""
        try:
            if self._jobs is not None:
                await self._jobs.stop()
        finally:
            await self._engine.stop()

    async def infer(
        self, inputs: Sequence[object], params: Mapping[str, object], request: RequestContext
    ) -> list[bytes]:
        """Run the inputs of one request; see ``Engine.infer_many``.

        Parameters
        ----------
        inputs : Sequence[object]
            Raw inputs.
        params : Mapping[str, object]
            Request parameters.
        request : RequestContext
            Record that receives the timings, also when the request fails.

        Returns
        -------
        list[bytes]
            JSON entries of the ``data`` list, in the order of `inputs`.
        """
        outputs = await self._engine.infer_many(inputs, params, request=request)
        return [encode_json(data_entry(index, self.task, output)) for index, output in enumerate(outputs)]

    async def render_metrics(self) -> bytes:
        """Write the metrics of this process.

        Returns
        -------
        bytes
            Prometheus text format.
        """
        if self._jobs is not None:
            await self._jobs.update_metrics()
        return self._metrics.render()


@dataclass(frozen=True, slots=True)
class ApiSetup:
    """What an API server has to know before it can listen.

    Attributes
    ----------
    config : ServerConfig
        Settings of the server. They may contain the API key, which is why
        they travel over the socket and not on the command line.
    model_name : str
        Name clients use for the model.
    task : str
        Task of the model.
    input_format : InputFormat
        How the model's inputs look in a request.
    params_schema : Mapping[str, object]
        JSON schema of the parameters.
    has_jobs : bool
        Whether background jobs are on.
    """

    config: ServerConfig
    model_name: str
    task: str
    input_format: InputFormat
    params_schema: Mapping[str, object]
    has_jobs: bool

    @classmethod
    def of(cls, backend: Backend, config: ServerConfig, model_name: str) -> "ApiSetup":
        """Describe a backend.

        Parameters
        ----------
        backend : Backend
            Backend that the API servers will share.
        config : ServerConfig
            Settings of the server.
        model_name : str
            Name clients use for the model.

        Returns
        -------
        ApiSetup
            The description.
        """
        return cls(
            config=config,
            model_name=model_name,
            task=backend.task,
            input_format=backend.input_format,
            params_schema=backend.params_schema(),
            has_jobs=backend.jobs is not None,
        )


class BackendHost:
    """Lets API servers in other processes use one backend.

    It neither starts nor stops the backend.

    Parameters
    ----------
    backend : Backend
        Backend of this process.
    setup : ApiSetup
        Its description for the API servers.
    with_messages : bool
        Whether the API servers may log the messages of the model's
        exceptions, which may quote a client's input.
    on_ready : Callable[[], None]
        Called whenever an API server has begun to accept connections.
    """

    def __init__(
        self,
        backend: Backend,
        setup: ApiSetup,
        *,
        with_messages: bool = False,
        on_ready: Callable[[], None] = lambda: None,
    ) -> None:
        self._backend: Backend = backend
        self._setup: ApiSetup = setup
        self._with_messages: bool = with_messages
        self._on_ready: Callable[[], None] = on_ready
        self._channels: list[Channel] = []

    def new_channel(self) -> Channel:
        """Create the end of a connection to one more API server.

        Returns
        -------
        Channel
            Channel to open; its metrics are part of the server's from now on.
        """
        handlers: dict[str, Handler] = {
            "setup": self._describe,
            "ready": self._note_ready,
            "infer": self._infer,
            "metrics": self._render_metrics,
        }
        jobs = self._backend.jobs
        if jobs is not None:
            handlers |= {
                "jobs.submit": jobs.submit,
                "jobs.find": jobs.find,
                "jobs.results": jobs.results,
                "jobs.cancel": jobs.cancel,
            }
        channel = Channel(handlers, with_messages=self._with_messages)
        self._channels.append(channel)
        return channel

    async def _describe(self) -> ApiSetup:
        """Tell an API server what it serves.

        Returns
        -------
        ApiSetup
            The description.
        """
        return self._setup

    async def _note_ready(self) -> None:
        """Hear that an API server accepts connections."""
        self._on_ready()

    async def _infer(
        self, request_id: str, inputs: Sequence[object], params: Mapping[str, object], is_traced: bool
    ) -> tuple[list[bytes], Failure | None, RequestContext]:
        """Run a request of an API server.

        Parameters
        ----------
        request_id : str
            Its id.
        inputs : Sequence[object]
            Raw inputs.
        params : Mapping[str, object]
            Request parameters.
        is_traced : bool
            Whether to note the steps of the request.

        Returns
        -------
        tuple[list[bytes], Failure | None, RequestContext]
            JSON entries, or what went wrong, and the timings, which the log
            shows for failed requests too.
        """
        request = RequestContext(request_id, steps=[] if is_traced else None)
        try:
            return await self._backend.infer(inputs, params, request), None, request
        except Exception as exc:
            return [], Failure.of(exc, with_messages=self._with_messages), request

    async def _render_metrics(self) -> bytes:
        """Add up the metrics of all processes.

        A scrape reaches any one of the API servers, so none of them can
        answer it alone. If one does not reply, the scrape fails: counters
        without its share would look as if they had been reset.

        Returns
        -------
        bytes
            Prometheus text format.
        """
        async with asyncio.timeout(_METRICS_SECONDS):
            others = await asyncio.gather(*(channel.call("metrics") for channel in self._channels if channel.is_open))
        return render_metrics([self._backend.metrics.collect(), *cast(list[list[Metric]], others)])


class RemoteBackend:
    """The backend of another process, for an API server.

    Create it with :meth:`connect`.

    Parameters
    ----------
    channel : Channel
        Open connection to a :class:`BackendHost`.
    setup : ApiSetup
        What the host said about itself.
    metrics : ServerMetrics
        Metrics of this process.
    """

    def __init__(self, channel: Channel, setup: ApiSetup, metrics: ServerMetrics) -> None:
        self._channel: Channel = channel
        self._setup: ApiSetup = setup
        self._metrics: ServerMetrics = metrics
        self._jobs: JobService | None = _RemoteJobs(channel) if setup.has_jobs else None

    @classmethod
    async def connect(cls, connection: socket.socket) -> "RemoteBackend":
        """Open the connection and ask what is served.

        Parameters
        ----------
        connection : socket.socket
            Socket whose other end belongs to a :class:`BackendHost`.

        Returns
        -------
        RemoteBackend
            Backend that is ready for requests.
        """
        metrics = ServerMetrics()

        async def collect() -> list[Metric]:
            """Report the metrics of this process.

            Returns
            -------
            list[Metric]
                Current values.
            """
            return metrics.collect()

        channel = Channel({"metrics": collect})
        await channel.open(connection)
        return cls(channel, cast(ApiSetup, await channel.call("setup")), metrics)

    @property
    def setup(self) -> ApiSetup:
        """What the host said about itself."""
        return self._setup

    @property
    def task(self) -> str:
        """Task of the model, which names the endpoint."""
        return self._setup.task

    @property
    def input_format(self) -> InputFormat:
        """How the model's inputs look in a request."""
        return self._setup.input_format

    @property
    def metrics(self) -> ServerMetrics:
        """Metrics that the HTTP API of this process updates."""
        return self._metrics

    @property
    def jobs(self) -> JobService | None:
        """Background jobs; ``None`` if they are off."""
        return self._jobs

    @property
    def is_running(self) -> bool:
        """Whether the other process can be reached."""
        return self._channel.is_open

    def params_schema(self) -> Mapping[str, object]:
        """Describe the parameters of the model.

        Returns
        -------
        Mapping[str, object]
            JSON schema whose references fit an OpenAPI document.
        """
        return self._setup.params_schema

    async def start(self) -> None:
        """Do nothing: the host has started the engine."""

    async def stop(self) -> None:
        """Disconnect; the engine keeps running for the others."""
        await self._channel.close()

    async def report_ready(self) -> None:
        """Tell the host that this process accepts connections."""
        _ = await self._channel.call("ready")

    async def wait_lost(self) -> None:
        """Return once the connection has ended, whoever ended it."""
        await self._channel.wait_closed()

    async def infer(
        self, inputs: Sequence[object], params: Mapping[str, object], request: RequestContext
    ) -> list[bytes]:
        """Run the inputs of one request in the other process.

        Parameters
        ----------
        inputs : Sequence[object]
            Raw inputs.
        params : Mapping[str, object]
            Request parameters.
        request : RequestContext
            Record that receives the timings, also when the request fails.

        Returns
        -------
        list[bytes]
            JSON entries of the ``data`` list, in the order of `inputs`.

        Raises
        ------
        Exception
            As ``Engine.infer_many``; unexpected errors of the model arrive as
            :class:`anybatch.server.logs.ReportedError`.
        """
        answer = await self._channel.call("infer", request.request_id, inputs, params, request.steps is not None)
        entries, failure, record = cast(tuple[list[bytes], Failure | None, RequestContext], answer)
        request.stages = record.stages
        request.remotes = record.remotes
        request.decode_seconds = record.decode_seconds
        request.has_reached_model = record.has_reached_model
        request.tokens = record.tokens
        request.steps = record.steps
        if failure is not None:
            raise failure.to_error()
        return entries

    async def render_metrics(self) -> bytes:
        """Write the metrics of all processes.

        Returns
        -------
        bytes
            Prometheus text format.
        """
        return cast(bytes, await self._channel.call("metrics"))


class _RemoteJobs:
    """The job service of another process; :class:`JobService` describes it.

    Parameters
    ----------
    channel : Channel
        Open connection to a host that has jobs.
    """

    def __init__(self, channel: Channel) -> None:
        self._channel: Channel = channel

    async def submit(
        self, job_id: str, client: str | None, inputs: Sequence[object], params: Mapping[str, object]
    ) -> Job:
        """Accept a job.

        Parameters
        ----------
        job_id : str
            New id.
        client : str | None
            Who may see the job.
        inputs : Sequence[object]
            Raw inputs; at least one.
        params : Mapping[str, object]
            Request parameters.

        Returns
        -------
        Job
            The job, queued.
        """
        return cast(Job, await self._channel.call("jobs.submit", job_id, client, inputs, params))

    async def find(self, job_id: str, client: str | None) -> Job | None:
        """Look up a job on behalf of a client.

        Parameters
        ----------
        job_id : str
            Id from the client.
        client : str | None
            Who asks.

        Returns
        -------
        Job | None
            ``None`` also for the job of another client.
        """
        return cast(Job | None, await self._channel.call("jobs.find", job_id, client))

    async def results(self, job: Job) -> list[bytes]:
        """Read the results of a job.

        Parameters
        ----------
        job : Job
            A job from :meth:`find`.

        Returns
        -------
        list[bytes]
            JSON entries in the order of the inputs.
        """
        return cast(list[bytes], await self._channel.call("jobs.results", job))

    async def cancel(self, job: Job) -> Job | None:
        """Cancel a job; a finished one stays as it is.

        Parameters
        ----------
        job : Job
            A job from :meth:`find`.

        Returns
        -------
        Job | None
            The new state; ``None`` if the job has just expired.
        """
        return cast(Job | None, await self._channel.call("jobs.cancel", job))
