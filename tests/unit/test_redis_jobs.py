"""Jobs in Redis: what several servers share, and what breaks between them."""

import asyncio
import json
from collections.abc import Generator
from pathlib import Path
from typing import override
from unittest.mock import AsyncMock

import pytest
import redis
from server_modes import ServeHttp
from structlog.testing import capture_logs

from anybatch import Engine, Model, Params
from anybatch.config import ConfigError, load_settings
from anybatch.server.app import ServerSettings
from anybatch.server.backend import LocalBackend
from anybatch.server.jobs import (
    MAX_ATTEMPTS,
    Job,
    JobInput,
    JobRunner,
    JobStatus,
    JobStoreFullError,
    JobStoreUnavailableError,
)
from anybatch.server.metrics import ServerMetrics
from anybatch.server.redis_jobs import RedisJobStore
from anybatch.serving import create_app

pytestmark = pytest.mark.anyio
_LEASE_SECONDS = 0.2


@pytest.fixture
def raw(redis_url: str) -> Generator[redis.Redis, None, None]:
    """Redis without any jobs."""
    with redis.Redis.from_url(redis_url) as client:
        _ = client.flushall()
        yield client


async def crash(store: RedisJobStore) -> None:
    """Leave without a word, as a killed process does."""
    assert store._heartbeat is not None  # pyright: ignore[reportPrivateUsage]
    _ = store._heartbeat.cancel()  # pyright: ignore[reportPrivateUsage]
    await store._claims.aclose()  # pyright: ignore[reportPrivateUsage]
    await store._redis.aclose()  # pyright: ignore[reportPrivateUsage]


async def test_servers_share_jobs_but_not_inputs(raw: redis.Redis, redis_url: str) -> None:
    first, second = RedisJobStore(redis_url, "toy"), RedisJobStore(redis_url, "toy")
    created = await first.create("job", "app", [b"file", {"a": "й"}, 3], {"conf": 0.5})
    one, two = await asyncio.gather(first.claim(2), second.claim(2))
    items = sorted([*one, *two], key=lambda item: item.index)
    assert items == [
        JobInput("job", index, value, {"conf": 0.5}, 1) for index, value in enumerate([b"file", {"a": "й"}, 3])
    ]
    for item in items:
        # By the server that did not claim it, for half of them.
        _ = await first.finish("job", item.index, b"%d" % item.index, is_error=item.index == 0, tokens=item.index)
    job = await second.get("job")
    assert job is not None and job.finished_at is not None
    assert job == Job("job", "app", "toy", JobStatus.COMPLETED, 3, 2, 1, created.created_at, job.finished_at, 3)
    assert await second.results("job") == [b"0", b"1", b"2"]
    assert await second.count_unfinished() == 0
    await first.close()
    await second.close()


async def test_nothing_of_a_job_is_left_behind(raw: redis.Redis, redis_url: str) -> None:
    store = RedisJobStore(redis_url, "toy", max_input_bytes=10, ttl_seconds=100)
    _ = await store.create("done", None, [b"12345678"], {})
    with pytest.raises(JobStoreFullError):
        _ = await store.create("more", None, [b"12345678"], {})
    _ = await store.claim(1)
    _ = await store.finish("done", 0, b"{}", is_error=False)
    assert await store.finish("done", 0, b"{}", is_error=False) is None
    _ = await store.create("stopped", None, [b"1234", b"5678"], {})
    _ = await store.claim(1)
    assert await store.cancel("stopped")
    assert not await store.cancel("stopped")
    assert await store.finish("stopped", 0, b"{}", is_error=False) is None
    await store.close()
    assert raw.get("anybatch:v1:toy:input_bytes") == b"0"
    lasting = {key for key in raw.scan_iter() if raw.ttl(key) == -1}
    assert lasting == {b"anybatch:v1:toy:input_bytes", b"anybatch:v1:toy:seq"}
    assert 90 < raw.ttl("anybatch:v1:toy:job:done") <= 100
    assert 90 < raw.ttl("anybatch:v1:toy:job:done:results") <= 100


async def test_inputs_of_a_crashed_server_go_to_another(raw: redis.Redis, redis_url: str) -> None:
    crashed = RedisJobStore(redis_url, "toy", lease_seconds=_LEASE_SECONDS)
    alive = RedisJobStore(redis_url, "toy", lease_seconds=_LEASE_SECONDS)
    _ = await crashed.create("job", None, ["a", "b"], {})
    (held,) = await alive.claim(1)
    (lost,) = await crashed.claim(1)
    await crash(crashed)
    assert await alive.claim(2) == []
    # Longer than the lease: the one of a running server is renewed.
    await asyncio.sleep(_LEASE_SECONDS * 2)
    (taken,) = await alive.claim(2)
    assert (held.index, lost.index, taken.index, taken.attempts) == (0, 1, 1, 2)
    # The other one was only slow; its outcome counts, and only once.
    assert await crashed.finish("job", 1, b"1", is_error=False) is not None
    assert await alive.finish("job", 1, b"2", is_error=False) is None
    assert await alive.results("job") == [b"1"]
    await alive.close()
    await crashed.close()


async def test_orderly_stop_returns_inputs_at_once_and_is_not_an_attempt(raw: redis.Redis, redis_url: str) -> None:
    first, second = RedisJobStore(redis_url, "toy"), RedisJobStore(redis_url, "toy")
    _ = await first.create("job", None, ["a"], {})
    _ = await first.claim(1)
    await first.close()
    (item,) = await second.claim(1)
    assert item.attempts == 1
    await second.close()


async def test_claim_whose_answer_was_lost_is_repeated(
    raw: redis.Redis, redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RedisJobStore(redis_url, "toy")
    _ = await store.create("job", None, ["a", "b"], {})
    (held,) = await store.claim(1)
    run = store._run  # pyright: ignore[reportPrivateUsage]

    async def lose(*arguments: object, **options: object) -> object:
        _ = await run(*arguments, **options)  # pyright: ignore[reportArgumentType]
        raise redis.ConnectionError

    with monkeypatch.context() as patch:
        patch.setattr(store, "_run", lose)
        with pytest.raises(redis.ConnectionError):
            _ = await store.claim(1)
    (again,) = await store.claim(5)
    await store.close()
    assert (held.index, again.index) == (0, 1)


async def test_full_redis_refuses_jobs_but_finishes_the_ones_it_has(raw: redis.Redis, redis_url: str) -> None:
    store = RedisJobStore(redis_url, "toy", lease_seconds=_LEASE_SECONDS)
    _ = await store.create("job", None, ["a", "b", "c"], {})
    _ = raw.config_set("maxmemory", 1)
    try:
        with pytest.raises(JobStoreFullError):
            _ = await store.create("more", None, ["a"], {})
        with capture_logs() as logs:
            (item, _) = await store.claim(2)
            await asyncio.sleep(_LEASE_SECONDS * 2)
        assert logs == []
        assert await store.finish("job", item.index, b"{}", is_error=False) is not None
        assert await store.cancel("job")
        await store.close()
    finally:
        _ = raw.config_set("maxmemory", 0)


async def test_many_results_at_once_wait_for_a_connection(raw: redis.Redis, redis_url: str) -> None:
    store = RedisJobStore(redis_url, "toy")
    _ = await store.create("job", None, list(range(300)), {})
    claimed = await store.claim(300)
    jobs = await asyncio.gather(*(store.finish("job", item.index, b"1", is_error=False) for item in claimed))
    await store.close()
    assert sum(job is not None and job.finished_at is not None for job in jobs) == 1


async def test_client_is_told_to_retry_while_redis_is_away(
    raw: redis.Redis, redis_url: str, serve_http: ServeHttp, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RedisJobStore(redis_url, "toy")
    backend = LocalBackend(Engine(Upper()), ServerMetrics(), store)
    async with serve_http(backend, ServerSettings(model_name="toy")) as client:
        with monkeypatch.context() as patch:
            error = JobStoreUnavailableError("The storage does not answer.")
            patch.setattr(store, "_run", AsyncMock(side_effect=error))
            responses = [
                await client.post("/v1/echo", json={"input": "a", "background": True}),
                await client.get("/v1/jobs/unknown"),
            ]
            ordinary = await client.post("/v1/echo", json={"input": "a"})
    assert [response.status_code for response in responses] == [503, 503]
    assert responses[0].json()["error"]["message"] == str(error)
    assert ordinary.status_code == 200


class Upper(Model[str]):
    """Notes what it was given."""

    task = "echo"

    def __init__(self) -> None:
        self.seen: list[str] = []

    @override
    async def run(self, item: str, params: Params) -> str:
        self.seen.append(item)
        await asyncio.sleep(0.01)
        return item.upper()


def runner_of(model: Upper, store: RedisJobStore) -> tuple[Engine, JobRunner]:
    engine = Engine(model, background_limit=2)
    return engine, JobRunner(
        engine,
        store,
        ServerMetrics(),
        encode=lambda _, output: json.dumps(output).encode(),
        encode_error=lambda _, status, message: json.dumps([status, message]).encode(),
    )


async def test_idle_server_helps_with_a_job_sent_to_another(raw: redis.Redis, redis_url: str) -> None:
    models, stores = [Upper(), Upper()], [RedisJobStore(redis_url, "toy") for _ in range(2)]
    for store in stores:
        store.poll_seconds = 0.02
    servers = [runner_of(model, store) for model, store in zip(models, stores, strict=True)]
    for engine, runner in servers:
        await engine.start()
        await runner.start()
    texts = [f"text {index}" for index in range(40)]
    _ = await servers[0][1].submit("job", None, texts, {})
    async with asyncio.timeout(10):
        while (job := await servers[1][1].find("job", None)) is None or job.finished_at is None:
            await asyncio.sleep(0.01)
    results = await servers[1][1].results(job)
    for engine, runner in servers:
        await runner.stop()
        await engine.stop()
    assert [json.loads(entry) for entry in results] == [text.upper() for text in texts]
    assert all(model.seen for model in models)
    assert sorted(models[0].seen + models[1].seen) == sorted(texts)


async def test_input_that_keeps_crashing_servers_is_given_up(raw: redis.Redis, redis_url: str) -> None:
    for number in range(MAX_ATTEMPTS):
        store = RedisJobStore(redis_url, "toy", lease_seconds=0.01)
        if number == 0:
            _ = await store.create("job", None, ["killer"], {})
        assert len(await store.claim(1)) == 1
        await crash(store)
        await asyncio.sleep(0.02)
    model = Upper()
    engine, runner = runner_of(model, RedisJobStore(redis_url, "toy"))
    await engine.start()
    await runner.start()
    async with asyncio.timeout(10):
        while (job := await runner.find("job", None)) is None or job.finished_at is None:
            await asyncio.sleep(0.01)
    await runner.stop()
    await engine.stop()
    assert job.status is JobStatus.FAILED
    assert model.seen == []


async def test_metrics_and_stop_survive_the_loss_of_redis(
    raw: redis.Redis, redis_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = RedisJobStore(redis_url, "toy")
    engine, runner = runner_of(Upper(), store)
    await engine.start()
    await runner.start()
    monkeypatch.setattr(store, "_run", AsyncMock(side_effect=JobStoreUnavailableError))
    with capture_logs() as logs:
        await runner.update_metrics()
        await runner.stop()
    await engine.stop()
    assert {"job_store_failed", "job_store_unreachable"} <= {entry["event"] for entry in logs}


def test_url_is_checked_before_the_model_loads_and_never_quoted(tmp_path: Path) -> None:
    for url in ("http://:secret@host", "redis://:sec/ret@host:1", "redis://:secret@127.0.0.1:1"):
        with pytest.raises(ValueError, match="Redis|redis") as caught:
            _ = RedisJobStore(url, "toy")
        assert "sec" not in str(caught.value).replace("seconds", "")
    with pytest.raises(ConfigError, match="exclude each other"):
        _ = create_app(Upper(), jobs_dir=tmp_path, jobs_redis_url="redis://localhost")
    config = tmp_path / "config.yaml"
    _ = config.write_text("jobs_redis_url: redis://:secret@host")
    with pytest.raises(ConfigError, match="ANYBATCH_JOBS_REDIS_URL"):
        _ = load_settings({"config": config}, {})


def test_redis_that_may_evict_jobs_is_reported(raw: redis.Redis, redis_url: str) -> None:
    _ = raw.config_set("maxmemory-policy", "allkeys-lru")
    try:
        with capture_logs() as logs:
            _ = RedisJobStore(redis_url, "toy")
    finally:
        _ = raw.config_set("maxmemory-policy", "noeviction")
    assert [entry["event"] for entry in logs] == ["jobs_may_be_evicted"]
