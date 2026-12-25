"""Background jobs: the store, the HTTP API, and what survives a restart."""

import asyncio
import shutil
import sqlite3
import stat
import threading
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import replace
from pathlib import Path
from typing import override

import httpx
import pytest
from server_modes import ServeHttp
from structlog.testing import capture_logs

from anybatch import Engine, InvalidInputError, Model, Params, batched
from anybatch.server.app import ServerSettings, create_app
from anybatch.server.auth import KeyFile
from anybatch.server.backend import LocalBackend
from anybatch.server.jobs import MAX_ATTEMPTS, JobInput, JobStatus, JobStore, JobStoreFullError, Pace
from anybatch.server.metrics import ServerMetrics
from anybatch.server.redis_jobs import RedisJobStore
from anybatch.server.sqlite_jobs import SqliteJobStore

pytestmark = pytest.mark.anyio
SETTINGS = ServerSettings(model_name="toy", access_log_sample=1.0)


class Clock:
    """Unix time that moves only when a test moves it."""

    def __init__(self) -> None:
        self.now: float = 1_000_000.0

    def __call__(self) -> float:
        return self.now


class EchoParams(Params):
    suffix: str = ""


class Echo(Model[str, EchoParams]):
    """Returns its input; fails on "crash" and rejects "wrong"."""

    task = "echo"

    def __init__(self) -> None:
        self.entered: threading.Event = threading.Event()
        self.gate: threading.Event = threading.Event()
        self.gate.set()
        self.batches: list[list[str]] = []

    @batched(max_batch_size=2, max_wait_ms=0)
    def forward(self, texts: list[str]) -> list[str]:
        self.batches.append(texts)
        self.entered.set()
        assert self.gate.wait(10)
        if "crash" in texts:
            raise ValueError("private text")
        return texts

    @override
    async def run(self, item: str, params: EchoParams) -> str:
        if item == "wrong":
            raise InvalidInputError("The text is wrong.")
        return await self.forward(item) + params.suffix

    async def wait_entered(self) -> None:
        assert await asyncio.to_thread(self.entered.wait, 10)


type ClientFor = Callable[..., AbstractAsyncContextManager[httpx.AsyncClient]]


type OpenStore = Callable[[Path], JobStore]


@pytest.fixture(params=["sqlite", "redis"])
def open_store(request: pytest.FixtureRequest) -> OpenStore:
    """Open the jobs kept under a name, which is a directory for either store."""
    if request.param == "sqlite":
        return lambda directory: SqliteJobStore(directory, "toy")
    url: str = request.getfixturevalue("redis_url")
    return lambda directory: RedisJobStore(url, f"toy {directory}")


@pytest.fixture
def client_for(serve_http: ServeHttp, open_store: OpenStore) -> ClientFor:
    def build(
        model: Echo, directory: Path, settings: ServerSettings = SETTINGS, **options: float
    ) -> AbstractAsyncContextManager[httpx.AsyncClient]:
        engine = Engine(model, **options)  # pyright: ignore[reportArgumentType]
        backend = LocalBackend(engine, ServerMetrics(), open_store(directory), jobs_per_minute=settings.jobs_per_minute)
        return serve_http(backend, settings)

    return build


async def submit(client: httpx.AsyncClient, inputs: list[str], **params: object) -> str:
    response = await client.post("/v1/echo", json={"input": inputs, "background": True, **params})
    assert response.status_code == 202, response.text
    return response.json()["id"]


async def poll(client: httpx.AsyncClient, job_id: str, until: Callable[[dict], bool]) -> dict:
    async with asyncio.timeout(10):
        while True:
            job = (await client.get(f"/v1/jobs/{job_id}")).json()
            if until(job):
                return job
            await asyncio.sleep(0.001)


async def finished(client: httpx.AsyncClient, job_id: str) -> dict:
    return await poll(client, job_id, lambda job: job["finished"] is not None)


# --- HTTP API ---


async def test_job_gives_the_same_data_as_an_ordinary_request(client_for: ClientFor, tmp_path: Path) -> None:
    texts = [f"text {index}" for index in range(9)]
    async with client_for(Echo(), tmp_path) as client:
        ordinary = (await client.post("/v1/echo", json={"input": texts, "suffix": "!"})).json()
        accepted = await client.post("/v1/echo", json={"input": texts, "suffix": "!", "background": True})
        job = await finished(client, accepted.json()["id"])
        metrics = (await client.get("/metrics")).text
    assert accepted.status_code == 202
    assert accepted.json()["status"] == "queued"
    assert "data" not in accepted.json()
    assert job["status"] == "completed"
    assert job["progress"] == {"total": 9, "completed": 9, "failed": 0}
    assert job["data"] == ordinary["data"]
    assert job["usage"] == ordinary["usage"]
    assert "anybatch:inputs_total 18.0" in metrics
    assert "anybatch:jobs_unfinished 0.0" in metrics


async def test_tokens_of_completed_inputs_are_summed(client_for: ClientFor, tmp_path: Path) -> None:
    class Counting(Echo):
        @override
        async def run(self, item: str, params: EchoParams) -> str:
            self.count_tokens(len(item))
            return await super().run(item, params)

    async with client_for(Counting(), tmp_path) as client:
        job = await finished(client, await submit(client, ["ab", "wrong", "abc"]))
        metrics = (await client.get("/metrics")).text
    assert job["usage"] == {"inputs": 2, "prompt_tokens": 5, "total_tokens": 5}
    assert "anybatch:prompt_tokens_total 5.0" in metrics


async def test_files_can_be_sent_as_a_job(tmp_path: Path) -> None:
    class Size(Model[object]):
        task = "size"

        @batched(max_wait_ms=0)
        def forward(self, files: list[object]) -> list[int]:
            return [len(file) if isinstance(file, bytes) else -1 for file in files]

    app = create_app(Engine(Size()), SETTINGS, ServerMetrics(), SqliteJobStore(tmp_path, "toy"))
    transport = httpx.ASGITransport(app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        files = [("file", b"\x00\xff"), ("file", b"abc")]
        accepted = await client.post("/v1/size", files=files, data={"background": "true"})
        job = await finished(client, accepted.json()["id"])
    assert [entry["output"] for entry in job["data"]] == [2, 3]


async def test_bad_inputs_fail_alone(client_for: ClientFor, tmp_path: Path) -> None:
    with capture_logs() as logs:
        async with client_for(Echo(), tmp_path) as client:
            job = await finished(client, await submit(client, ["a", "crash", "wrong", "b"]))
            hopeless = await finished(client, await submit(client, ["crash"]))
    assert job["status"] == "completed"
    assert job["progress"] == {"total": 4, "completed": 2, "failed": 2}
    assert job["usage"] == {"inputs": 2}
    assert [entry.get("output") for entry in job["data"]] == ["a", None, None, "b"]
    crashed, wrong = job["data"][1:3]
    assert crashed["index"] == 1
    assert crashed["error"]["code"] == 500
    assert job["id"] in crashed["error"]["message"]
    assert "private" not in str(job)
    assert wrong["error"] == {"message": "The text is wrong.", "type": "invalid_request_error", "code": 400}
    assert hopeless["status"] == "failed"
    assert {entry["event"] for entry in logs} >= {"job_input_failed", "job_finished"}


async def test_wrong_parameters_are_refused_at_once(client_for: ClientFor, tmp_path: Path) -> None:
    async with client_for(Echo(), tmp_path) as client:
        unknown = await client.post("/v1/echo", json={"input": "a", "background": True, "sufix": "!"})
        flag = await client.post("/v1/echo", json={"input": "a", "background": 1})
        missing = await client.get("/v1/jobs/echo-1")
    assert unknown.status_code == 400
    assert "sufix" in unknown.json()["error"]["message"]
    assert flag.status_code == 400
    assert missing.status_code == 404


async def test_jobs_are_off_without_a_store() -> None:
    app = create_app(Engine(Echo()), SETTINGS, ServerMetrics())
    transport = httpx.ASGITransport(app)
    async with app.router.lifespan_context(app), httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        response = await client.post("/v1/echo", json={"input": "a", "background": True})
        schema = (await client.get("/openapi.json")).json()
    assert response.status_code == 400
    assert "--jobs-dir" in response.json()["error"]["message"]
    assert not any("jobs" in path for path in schema["paths"])


async def test_ordinary_request_overtakes_a_job(client_for: ClientFor, tmp_path: Path) -> None:
    model = Echo()
    model.gate.clear()
    async with client_for(model, tmp_path, max_pending=1, timeout_seconds=5) as client:
        job_id = await submit(client, [f"job {index}" for index in range(10)])
        await model.wait_entered()
        # The job does not count against max_pending=1.
        urgent = asyncio.create_task(client.post("/v1/echo", json={"input": "urgent"}))
        while "requests_waiting 1.0" not in (await client.get("/metrics")).text:
            await asyncio.sleep(0)
        model.gate.set()
        assert (await urgent).status_code == 200
        _ = await finished(client, job_id)
    turn = next(index for index, batch in enumerate(model.batches) if "urgent" in batch)
    assert turn == 1
    # The free place in its batch goes to the job.
    assert len(model.batches[turn]) == 2


async def test_concurrency_limits_the_share_of_a_job_in_a_batch(client_for: ClientFor, tmp_path: Path) -> None:
    model = Echo()
    async with client_for(model, tmp_path, background_limit=1) as client:
        job = await finished(client, await submit(client, [str(index) for index in range(6)]))
    assert job["progress"]["completed"] == 6
    assert [len(batch) for batch in model.batches] == [1] * 6


async def test_rate_limit_holds_back_jobs_but_not_requests(client_for: ClientFor, tmp_path: Path) -> None:
    model = Echo()
    # One input per hour: the second one cannot start during the test.
    settings = replace(SETTINGS, jobs_per_minute=1 / 60)
    async with client_for(model, tmp_path, settings) as client:
        job_id = await submit(client, ["a", "b", "c"])
        _ = await poll(client, job_id, lambda job: job["progress"]["completed"] == 1)
        assert (await client.post("/v1/echo", json={"input": ["x", "y"]})).status_code == 200
        job = (await client.post(f"/v1/jobs/{job_id}/cancel")).json()
    assert job["progress"] == {"total": 3, "completed": 1, "failed": 0}
    assert not {"b", "c"} & {text for batch in model.batches for text in batch}


@pytest.mark.parametrize("per_minute", [30, 600, 60_000])
def test_pace_keeps_the_rate_and_does_not_save_up_idle_time(per_minute: float) -> None:
    pace = Pace(per_minute)
    started, bursts, now = 0, [], 1000.0
    while now < 1060:
        due = pace.due(now)
        pace.start(due)
        started += due
        bursts.append(due)
        now += 0.01
    assert started == pytest.approx(per_minute, rel=0.04)
    assert max(bursts) <= max(1, per_minute / 60 * 0.02)
    assert pace.due(now + 3600) == 1


async def test_cancelled_job_keeps_its_results_and_frees_the_model(client_for: ClientFor, tmp_path: Path) -> None:
    model = Echo()
    async with client_for(model, tmp_path) as client:
        model.gate.clear()
        job_id = await submit(client, [str(index) for index in range(50)])
        await model.wait_entered()
        cancelled = (await client.post(f"/v1/jobs/{job_id}/cancel")).json()
        again = (await client.post(f"/v1/jobs/{job_id}/cancel")).json()
        model.gate.set()
        after = await client.post("/v1/echo", json={"input": "next"})
        metrics = (await client.get("/metrics")).text
    assert cancelled["status"] == "cancelled"
    assert cancelled["data"] == []
    assert again == cancelled
    assert after.status_code == 200
    assert sum(map(len, model.batches)) == 3
    assert "anybatch:jobs_unfinished 0.0" in metrics


async def test_client_sees_only_its_own_jobs(client_for: ClientFor, tmp_path: Path) -> None:
    keys = tmp_path / "clients.keys"
    _ = keys.write_text("app: key-1\nbilling: key-2\n")
    settings = replace(SETTINGS, authenticator=KeyFile(keys))
    async with client_for(Echo(), tmp_path / "jobs", settings) as client:
        own, other = ({"authorization": f"Bearer key-{number}"} for number in (1, 2))
        accepted = await client.post("/v1/echo", json={"input": "a", "background": True}, headers=own)
        path = f"/v1/jobs/{accepted.json()['id']}"
        statuses = [
            (await client.get(path)).status_code,
            (await client.get(path, headers=other)).status_code,
            (await client.post(f"{path}/cancel", headers=other)).status_code,
            (await client.get(path, headers=own)).status_code,
        ]
        schema = (await client.get("/openapi.json")).json()
    assert statuses == [401, 404, 404, 200]
    assert schema["paths"]["/v1/jobs/{job_id}"]["get"]["security"] == [{"api_key": []}]


async def test_restart_continues_a_job_without_repeating_finished_inputs(client_for: ClientFor, tmp_path: Path) -> None:
    first, second = Echo(), Echo()
    async with client_for(first, tmp_path) as client:
        job_id = await submit(client, ["a", "b"], suffix="!")
        _ = await finished(client, job_id)
        first.gate.clear()
        first.entered.clear()
        interrupted = await submit(client, [str(index) for index in range(20)], suffix="!")
        await first.wait_entered()
        # Opens during the shutdown, so that the thread can end.
        threading.Timer(0.05, first.gate.set).start()
    async with client_for(second, tmp_path) as client:
        kept = await finished(client, job_id)
        resumed = await finished(client, interrupted)
    assert [entry["output"] for entry in kept["data"]] == ["a!", "b!"]
    assert [entry["output"] for entry in resumed["data"]] == [f"{index}!" for index in range(20)]
    assert not {"a", "b"} & {text for batch in second.batches for text in batch}


# --- store ---


async def test_small_job_does_not_wait_for_a_large_one(open_store: OpenStore, tmp_path: Path) -> None:
    store = open_store(tmp_path)
    _ = await store.create("large", None, list(range(100)), {})
    _ = await store.claim(3)
    _ = await store.create("small", None, ["x", "y"], {"conf": 0.5})
    claimed = await store.claim(3)
    await store.close()
    assert claimed[:2] == [
        JobInput("small", 0, "x", {"conf": 0.5}, 1),
        JobInput("small", 1, "y", {"conf": 0.5}, 1),
    ]
    assert (claimed[2].job_id, claimed[2].index) == ("large", 3)


async def test_input_is_deleted_with_its_result_and_job_expires(tmp_path: Path) -> None:
    clock = Clock()
    store = SqliteJobStore(tmp_path, "toy", ttl_seconds=100, max_input_bytes=10, clock=clock)
    _ = await store.create("job", None, [b"12345678"], {})
    with pytest.raises(JobStoreFullError):
        _ = await store.create("more", None, [b"12345678"], {})
    _ = await store.claim(1)
    job = await store.finish("job", 0, b"{}", is_error=False)
    assert job is not None and job.status is JobStatus.COMPLETED
    assert await store.finish("job", 0, b"{}", is_error=False) is None
    # The place of the finished input is free again.
    _ = await store.create("more", None, [b"12345678"], {})
    clock.now += 99
    assert await store.delete_expired() == 0
    clock.now += 2
    assert await store.delete_expired() == 1
    assert await store.get("job") is None
    assert await store.results("job") == []
    assert await store.get("more") is not None
    await store.close()


async def test_crash_returns_claimed_inputs_and_counts_the_attempt(tmp_path: Path) -> None:
    store = SqliteJobStore(tmp_path / "0", "toy")
    _ = await store.create("job", None, ["a"], {})
    for number in range(1, 3):
        (item,) = await store.claim(1)
        assert item.attempts == number
        # The files as a crash at this moment would leave them.
        _ = shutil.copytree(tmp_path / str(number - 1), tmp_path / str(number))
        await store.close()
        store = SqliteJobStore(tmp_path / str(number), "toy")
    await store.close()
    # An orderly stop is not held against the input.
    store = SqliteJobStore(tmp_path / "2", "toy")
    _ = await store.claim(1)
    await store.close()
    store = SqliteJobStore(tmp_path / "2", "toy")
    (item,) = await store.claim(1)
    await store.close()
    assert item.attempts == 3


async def test_input_that_keeps_crashing_the_server_is_given_up(serve_http: ServeHttp, tmp_path: Path) -> None:
    store = SqliteJobStore(tmp_path, "toy")
    _ = await store.create("job", None, ["killer", "fine"], {})
    await store.close()
    with sqlite3.connect(tmp_path / "jobs.sqlite3") as database:
        _ = database.execute("UPDATE inputs SET attempts = ? WHERE position = 0", (MAX_ATTEMPTS,))
    database.close()
    model = Echo()
    backend = LocalBackend(Engine(model), ServerMetrics(), SqliteJobStore(tmp_path, "toy"))
    async with serve_http(backend, SETTINGS) as client:
        job = await finished(client, "job")
    assert model.batches == [["fine"]]
    assert job["progress"] == {"total": 2, "completed": 1, "failed": 1}
    assert job["data"][0]["error"]["code"] == 500


async def test_directory_is_refused_when_it_cannot_be_used_safely(tmp_path: Path) -> None:
    store = SqliteJobStore(tmp_path / "jobs", "toy")
    _ = await store.create("job", None, ["a"], {})
    with pytest.raises(ValueError, match="perhaps another server"):
        _ = SqliteJobStore(tmp_path / "jobs", "toy")
    await store.close()
    with pytest.raises(ValueError, match="unfinished jobs for the model 'toy'"):
        _ = SqliteJobStore(tmp_path / "jobs", "other")
    _ = (tmp_path / "jobs.sqlite3").write_text("not a database, but long enough to look at" * 100)
    with pytest.raises(ValueError, match="not a file of anybatch"):
        _ = SqliteJobStore(tmp_path, "toy")


async def test_file_of_the_first_schema_is_upgraded(tmp_path: Path) -> None:
    store = SqliteJobStore(tmp_path, "toy")
    _ = await store.create("job", None, ["a"], {})
    await store.close()
    with sqlite3.connect(tmp_path / "jobs.sqlite3") as database:
        _ = database.execute("ALTER TABLE jobs DROP COLUMN tokens")
        _ = database.execute("PRAGMA user_version = 1")
    database.close()
    store = SqliteJobStore(tmp_path, "toy")
    _ = await store.claim(1)
    job = await store.finish("job", 0, b"{}", is_error=False, tokens=4)
    await store.close()
    assert job is not None and job.tokens == 4


async def test_finished_input_leaves_the_files_after_the_cleanup(tmp_path: Path) -> None:
    store = SqliteJobStore(tmp_path, "toy")
    _ = await store.create("job", None, [b"private" * 100_000], {})
    _ = await store.claim(1)
    _ = await store.finish("job", 0, b"{}", is_error=False)
    _ = await store.delete_expired()
    contents = [path.read_bytes() for path in tmp_path.iterdir()]
    await store.close()
    assert not any(b"private" in content for content in contents)
    assert sum(map(len, contents)) < 200_000


async def test_only_the_owner_can_read_the_files(tmp_path: Path) -> None:
    store = SqliteJobStore(tmp_path / "jobs", "toy")
    _ = await store.create("job", None, ["a"], {})
    modes = {path.name: stat.S_IMODE(path.stat().st_mode) for path in (tmp_path / "jobs").iterdir()}
    folder = stat.S_IMODE((tmp_path / "jobs").stat().st_mode)
    await store.close()
    assert folder == 0o700
    assert set(modes.values()) == {0o600}
