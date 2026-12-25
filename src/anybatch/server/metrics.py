"""Prometheus metrics of one server.

Labels stay few and bounded: a request id or a client's text in a label would
create a time series per value and exhaust Prometheus.
"""

from collections.abc import Iterable, Sequence
from copy import copy
from typing import override

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Metric,
    ProcessCollector,
    generate_latest,
)
from prometheus_client.registry import Collector
from prometheus_client.samples import Sample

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

    def collect(self) -> list[Metric]:
        """Read the current values, in a form that can be pickled.

        Returns
        -------
        list[Metric]
            All metrics of this process.
        """
        return list(self._registry.collect())

    def render(self) -> bytes:
        """Write the metrics of this process.

        Returns
        -------
        bytes
            Body for ``GET /metrics``.
        """
        return render_metrics([self.collect()])


class _Collected(Collector):
    """Metrics that were read before, for the function that renders a registry.

    Parameters
    ----------
    metrics : Sequence[Metric]
        The metrics.
    """

    def __init__(self, metrics: Sequence[Metric]) -> None:
        self._metrics: Sequence[Metric] = metrics

    @override
    def collect(self) -> Iterable[Metric]:
        """Return the metrics.

        Returns
        -------
        Iterable[Metric]
            The ones given to the constructor.
        """
        return self._metrics


def render_metrics(processes: Sequence[Sequence[Metric]]) -> bytes:
    """Write the metrics of a server that consists of one or more processes.

    Values are added up, those of ``process_*`` included, so CPU time and
    memory are the totals of the server. Of start times the earliest counts.

    Parameters
    ----------
    processes : Sequence[Sequence[Metric]]
        Result of :meth:`ServerMetrics.collect` in each process.

    Returns
    -------
    bytes
        Body for ``GET /metrics``, in the Prometheus text format.
    """
    metrics: dict[str, Metric] = {}
    samples: dict[str, dict[tuple[str, tuple[tuple[str, str], ...]], Sample]] = {}
    for metric in (metric for process in processes for metric in process):
        if metric.name not in metrics:
            metrics[metric.name] = copy(metric)
            samples[metric.name] = {}
        merged = samples[metric.name]
        for sample in metric.samples:
            key = (sample.name, tuple(sample.labels.items()))
            if key in merged:
                is_start = sample.name.endswith("_created") or sample.name == "process_start_time_seconds"
                combine = min if is_start else float.__add__
                sample = sample._replace(value=combine(float(merged[key].value), float(sample.value)))
            merged[key] = sample
    for name, metric in metrics.items():
        metric.samples = list(samples[name].values())
    registry = CollectorRegistry()
    registry.register(_Collected(list(metrics.values())))
    return generate_latest(registry)
