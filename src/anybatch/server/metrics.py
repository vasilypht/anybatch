"""Prometheus metrics of one server.

Labels stay few and bounded: a request id or a client's text in a label would
create a time series per value and exhaust Prometheus.
"""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, ProcessCollector, generate_latest

from anybatch.batcher import BatchReport

_SECONDS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60)
_BATCH_SIZES = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)


class ServerMetrics:
    """All metrics, in a registry of their own so that tests do not collide.

    Attributes
    ----------
    requests : Counter
        Finished requests by HTTP status.
    inputs : Counter
        Inputs of successful requests, the sum of ``usage.inputs`` in the
        responses.
    tokens : Counter
        Tokens of successful requests, the sum of ``usage.prompt_tokens``.
    duration : Histogram
        Seconds from the first byte of a request to its response.
    decode : Histogram
        Seconds a request spent decoding its inputs.
    running : Gauge
        Requests that have reached the model.
    waiting : Gauge
        Requests that have not reached the model yet.
    jobs_unfinished : Gauge
        Background jobs that are queued or in progress. Their inputs count in
        `inputs`, but they are not in `running` or `waiting`.
    """

    def __init__(self) -> None:
        self._registry: CollectorRegistry = CollectorRegistry()
        # CPU time and memory of the process; reports nothing outside Linux.
        _ = ProcessCollector(registry=self._registry)
        self.requests: Counter = Counter("anybatch:requests", "Finished requests.", ["status"], registry=self._registry)
        self.inputs: Counter = Counter(
            "anybatch:inputs", "Inputs processed in successful requests.", registry=self._registry
        )
        self.tokens: Counter = Counter(
            "anybatch:prompt_tokens", "Tokens processed in successful requests.", registry=self._registry
        )
        self.duration: Histogram = Histogram(
            "anybatch:request_duration_seconds", "Total time of a request.", buckets=_SECONDS, registry=self._registry
        )
        self.decode: Histogram = Histogram(
            "anybatch:decode_seconds", "Decoding time of a request.", buckets=_SECONDS, registry=self._registry
        )
        self.running: Gauge = Gauge(
            "anybatch:requests_running", "Requests that have reached the model.", registry=self._registry
        )
        self.waiting: Gauge = Gauge(
            "anybatch:requests_waiting", "Requests that wait for their first batch.", registry=self._registry
        )
        self.jobs_unfinished: Gauge = Gauge(
            "anybatch:jobs_unfinished", "Background jobs that are queued or in progress.", registry=self._registry
        )
        self._queue: Histogram = Histogram(
            "anybatch:queue_seconds",
            "Wait of an item for its batch.",
            ["stage"],
            buckets=_SECONDS,
            registry=self._registry,
        )
        self._infer: Histogram = Histogram(
            "anybatch:infer_seconds", "Run time of a batch.", ["stage"], buckets=_SECONDS, registry=self._registry
        )
        self._batch_size: Histogram = Histogram(
            "anybatch:batch_size", "Items in a batch.", ["stage"], buckets=_BATCH_SIZES, registry=self._registry
        )

    def record_batch(self, report: BatchReport) -> None:
        """Count a finished batch; pass this method to the engine.

        Parameters
        ----------
        report : BatchReport
            The batch.
        """
        self._infer.labels(report.stage).observe(report.infer_seconds)
        self._batch_size.labels(report.stage).observe(report.size)
        queue = self._queue.labels(report.stage)
        for seconds in report.queue_seconds:
            queue.observe(seconds)

    def render(self) -> bytes:
        """Write the metrics in the Prometheus text format.

        Returns
        -------
        bytes
            Body for ``GET /metrics``.
        """
        return generate_latest(self._registry)
