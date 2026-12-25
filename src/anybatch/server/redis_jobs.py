"""Background jobs in Redis, shared by several servers.

Any server with the same model takes inputs of any job and can answer for it.
All state is in Redis, under ``anybatch:v1:<model>:``::

    job:<id>            hash with the fields of the job and its counters
    job:<id>:inputs     hash, position -> input; deleted with its result
    job:<id>:attempts   hash, position -> how often it was handed out
    job:<id>:results    hash, position -> JSON entry for "data"
    waiting             sorted set of inputs, "<position>:<id>", by turn
    claimed             hash, "<position>:<id>" -> server that computes it
    servers             sorted set of servers by the end of their lease
    unfinished          set of the ids of unfinished jobs
    input_bytes, seq    size of unfinished inputs; number of the last job

Every operation is one Lua script, which Redis runs as a whole. Time is that
of Redis, so the clocks of the servers do not matter.

A server renews its lease while it runs. Once the lease of a crashed one has
ended, the next claim of any server puts its inputs back into the queue. A
server that only seemed dead does no harm: the first outcome of an input counts.
"""

import asyncio
import json
import uuid
from collections.abc import Mapping, Sequence
from typing import cast, override

import redis
import structlog
from pydantic_core import to_json
from redis.asyncio import BlockingConnectionPool, Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import OutOfMemoryError

from anybatch.server.jobs import Job, JobInput, JobStatus, JobStore, JobStoreFullError, JobStoreUnavailableError
from anybatch.server.logs import exception_field

_CONNECT_SECONDS = 5.0
_ANSWER_SECONDS = 15.0
_MIN_TTL_SECONDS = 60
# More operations at once wait for each other. Redis runs one at a time anyway.
_CONNECTIONS = 8
# The first byte of a stored input tells files and JSON apart.
_FILE, _JSON = b"f", b"j"

_logger = structlog.get_logger("anybatch.server")

# A script may run out of memory only before its first write: Redis then lets
# it go on. So those that free memory begin with a deletion, and work even
# when Redis is full.
_HEADER = """
local prefix = KEYS[1]
local time = redis.call('TIME')
local now = time[1] + time[2] / 1000000
local function job_key(id) return prefix .. 'job:' .. id end
local function split(member)
    local colon = string.find(member, ':', 1, true)
    return string.sub(member, 1, colon - 1), string.sub(member, colon + 1)
end
local function requeue(member)
    local position, id = split(member)
    redis.call('HDEL', prefix .. 'claimed', member)
    if redis.call('HEXISTS', job_key(id) .. ':inputs', position) == 1 then
        local seq = redis.call('HGET', job_key(id), 'seq')
        redis.call('ZADD', prefix .. 'waiting', position * 4294967296 + seq, member)
    end
end
local function close(id, status, ttl)
    redis.call('SREM', prefix .. 'unfinished', id)
    redis.call('HSET', job_key(id), 'status', status, 'finished_at', string.format('%.6f', now))
    redis.call('DEL', job_key(id) .. ':inputs', job_key(id) .. ':attempts')
    redis.call('EXPIRE', job_key(id), ttl)
    redis.call('EXPIRE', job_key(id) .. ':results', ttl)
end
"""

# ARGV: id, model, params, limit of bytes, client or nothing, inputs...
_CREATE = """
local id, key = ARGV[1], job_key(ARGV[1])
-- Sent again because the connection broke before the answer.
if redis.call('EXISTS', key) == 1 then return redis.call('HGETALL', key) end
local size = 0
for i = 6, #ARGV do size = size + #ARGV[i] - 1 end
if tonumber(redis.call('GET', prefix .. 'input_bytes') or 0) + size > tonumber(ARGV[4]) then return false end
local seq = redis.call('INCR', prefix .. 'seq')
redis.call('HSET', key, 'id', id, 'model', ARGV[2], 'params', ARGV[3], 'seq', seq, 'status', 'queued',
    'total', #ARGV - 5, 'completed', 0, 'failed', 0, 'created_at', string.format('%.6f', now))
if ARGV[5] ~= '' then redis.call('HSET', key, 'client', string.sub(ARGV[5], 2)) end
for i = 6, #ARGV do
    local position = i - 6
    redis.call('HSET', key .. ':inputs', position, ARGV[i])
    redis.call('ZADD', prefix .. 'waiting', position * 4294967296 + seq, string.format('%d:%s', position, id))
end
redis.call('INCRBY', prefix .. 'input_bytes', size)
redis.call('SADD', prefix .. 'unfinished', id)
return redis.call('HGETALL', key)
"""

# ARGV: server, seconds of the lease, limit, whether to check, members held...
_CLAIM = """
local server = ARGV[1]
local claimed = prefix .. 'claimed'
local expired = redis.call('ZREMRANGEBYSCORE', prefix .. 'servers', '-inf', now)
redis.call('ZADD', prefix .. 'servers', now + ARGV[2], server)
if expired > 0 or ARGV[4] == '1' then
    local held = {}
    for i = 5, #ARGV do held[ARGV[i]] = true end
    local entries = redis.call('HGETALL', claimed)
    for i = 1, #entries, 2 do
        local member, owner = entries[i], entries[i + 1]
        if owner == server then
            -- Handed out in an answer that never arrived.
            if ARGV[4] == '1' and not held[member] then requeue(member) end
        elseif not redis.call('ZSCORE', prefix .. 'servers', owner) then
            requeue(member)
        end
    end
end
local answer = {}
for _, member in ipairs(redis.call('ZRANGE', prefix .. 'waiting', 0, ARGV[3] - 1)) do
    redis.call('ZREM', prefix .. 'waiting', member)
    local position, id = split(member)
    local key = job_key(id)
    local raw = redis.call('HGET', key .. ':inputs', position)
    if raw then
        redis.call('HSET', claimed, member, server)
        local attempts = redis.call('HINCRBY', key .. ':attempts', position, 1)
        redis.call('HSET', key, 'status', 'in_progress')
        table.insert(answer, {id, tonumber(position), raw, redis.call('HGET', key, 'params'), attempts})
    end
end
return answer
"""

# ARGV: id, position, entry, field to count in, tokens or nothing, ttl
_FINISH = """
local id, position, key = ARGV[1], ARGV[2], job_key(ARGV[1])
local member = position .. ':' .. id
local size = redis.call('HSTRLEN', key .. ':inputs', position) - 1
if redis.call('HDEL', key .. ':inputs', position) == 0 then return false end
redis.call('HDEL', prefix .. 'claimed', member)
-- It waits again if this server seemed dead for a while.
redis.call('ZREM', prefix .. 'waiting', member)
redis.call('DECRBY', prefix .. 'input_bytes', size)
redis.call('HSET', key .. ':results', position, ARGV[3])
redis.call('HINCRBY', key, ARGV[4], 1)
if ARGV[5] ~= '' then redis.call('HINCRBY', key, 'tokens', ARGV[5]) end
local counts = redis.call('HMGET', key, 'completed', 'failed', 'total')
if counts[1] + counts[2] == tonumber(counts[3]) then
    close(id, tonumber(counts[1]) > 0 and 'completed' or 'failed', ARGV[6])
end
return redis.call('HGETALL', key)
"""

# ARGV: id, ttl
_CANCEL = """
local id, key = ARGV[1], job_key(ARGV[1])
if redis.call('SREM', prefix .. 'unfinished', id) == 0 then return 0 end
local size = 0
for _, position in ipairs(redis.call('HKEYS', key .. ':inputs')) do
    size = size + redis.call('HSTRLEN', key .. ':inputs', position) - 1
    redis.call('ZREM', prefix .. 'waiting', position .. ':' .. id)
    redis.call('HDEL', prefix .. 'claimed', position .. ':' .. id)
end
redis.call('DECRBY', prefix .. 'input_bytes', size)
close(id, 'cancelled', ARGV[2])
return 1
"""

# ARGV: server, seconds of the lease
_RENEW = """
redis.call('ZREM', prefix .. 'servers', ARGV[1])
redis.call('ZADD', prefix .. 'servers', now + ARGV[2], ARGV[1])
"""

# ARGV: server. An orderly stop does not count as an attempt.
_LEAVE = """
redis.call('ZREM', prefix .. 'servers', ARGV[1])
local entries = redis.call('HGETALL', prefix .. 'claimed')
for i = 1, #entries, 2 do
    if entries[i + 1] == ARGV[1] then
        requeue(entries[i])
        local position, id = split(entries[i])
        if redis.call('EXISTS', job_key(id) .. ':attempts') == 1 then
            redis.call('HINCRBY', job_key(id) .. ':attempts', position, -1)
        end
    end
end
"""


class RedisJobStore(JobStore):
    """Jobs in Redis, for any number of servers with the same model.

    Parameters
    ----------
    url : str
        Address of Redis: ``redis://``, ``rediss://`` for TLS, or ``unix://``.
        May contain a password, so it is never logged.
    model : str
        Served name of the model. Servers share the jobs of the same name.
    ttl_seconds : float
        How long a finished job is kept; at least a minute.
    max_input_bytes : int
        Most bytes of unfinished inputs, of all servers together.
    lease_seconds : float
        After this time without a sign of life, other servers take over what
        this one was computing.

    Raises
    ------
    ValueError
        If `url` is invalid or Redis cannot be used.
    """

    poll_seconds: float | None = 1.0

    def __init__(
        self,
        url: str,
        model: str,
        *,
        ttl_seconds: float = 24 * 3600,
        max_input_bytes: int = 10 * 1024**3,
        lease_seconds: float = 30.0,
    ) -> None:
        self._model: str = model
        self._ttl_seconds: int = max(_MIN_TTL_SECONDS, round(ttl_seconds))
        self._max_input_bytes: int = max_input_bytes
        self._lease_seconds: float = lease_seconds
        self._prefix: str = f"anybatch:v1:{model}:"
        self._server: str = uuid.uuid4().hex
        self._held: set[str] = set()
        self._is_unsure: bool = False
        self._heartbeat: asyncio.Task[None] | None = None
        _check(url)
        self._redis: Redis = _connect(url, _CONNECTIONS)
        # Every operation but a claim can be sent twice without harm.
        self._claims: Redis = _connect(url, 1, retry=Retry(NoBackoff(), 0))

    @override
    async def create(
        self, job_id: str, client: str | None, inputs: Sequence[object], params: Mapping[str, object]
    ) -> Job:
        """Store a new job; see :meth:`JobStore.create`.

        How much of it a crash of Redis itself can undo is a setting of Redis.

        Parameters
        ----------
        job_id : str
            Id that no other job has.
        client : str | None
            Who may see the job.
        inputs : Sequence[object]
            ``bytes`` or JSON values; at least one.
        params : Mapping[str, object]
            Parameters as JSON values.

        Returns
        -------
        Job
            The job, queued.

        Raises
        ------
        JobStoreFullError
            If the inputs do not fit under the limit or into Redis.
        """
        stored = [_FILE + raw if isinstance(raw, bytes) else _JSON + json.dumps(raw).encode() for raw in inputs]
        # A leading character tells an empty name from none.
        owner = "" if client is None else f"={client}"
        try:
            fields = await self._run(
                _CREATE, job_id, self._model, to_json(params), self._max_input_bytes, owner, *stored
            )
        except OutOfMemoryError as exc:
            raise JobStoreFullError("The storage for background work is full; retry later.") from exc
        if fields is None:
            raise JobStoreFullError("Too much background work is waiting; retry later.")
        return _job(cast(list[bytes], fields))

    @override
    async def get(self, job_id: str) -> Job | None:
        """Look a job up.

        Parameters
        ----------
        job_id : str
            Id of the job.

        Returns
        -------
        Job | None
            Its state, or ``None`` if there is no such job.
        """
        fields = cast(list[bytes], await self._run("return redis.call('HGETALL', job_key(ARGV[1]))", job_id))
        return _job(fields) if fields else None

    @override
    async def results(self, job_id: str) -> list[bytes]:
        """Read what has been computed.

        Parameters
        ----------
        job_id : str
            Id of the job.

        Returns
        -------
        list[bytes]
            JSON entries in the order of the inputs.
        """
        script = "return redis.call('HGETALL', job_key(ARGV[1]) .. ':results')"
        entries = _pairs(cast(list[bytes], await self._run(script, job_id)))
        return [entry for _, entry in sorted(entries.items(), key=lambda item: int(item[0]))]

    @override
    async def claim(self, limit: int) -> list[JobInput]:
        """Take inputs to compute, the first ones of every job before the second ones.

        Parameters
        ----------
        limit : int
            Most inputs to take.

        Returns
        -------
        list[JobInput]
            Empty if nothing is waiting.
        """
        if self._heartbeat is None:
            self._heartbeat = asyncio.create_task(self._renew())
        is_check = self._is_unsure
        # Until the answer is here, Redis may have handed out inputs that this
        # server does not know of.
        self._is_unsure = True
        rows = cast(
            list[tuple[bytes, int, bytes, bytes, int]],
            await self._run(
                _CLAIM,
                self._server,
                self._lease_seconds,
                limit,
                int(is_check),
                *(self._held if is_check else ()),
                client=self._claims,
            ),
        )
        self._is_unsure = False
        claimed = [
            JobInput(
                job_id.decode(),
                position,
                raw[1:] if raw[:1] == _FILE else json.loads(raw[1:]),
                json.loads(params),
                attempts,
            )
            for job_id, position, raw, params, attempts in rows
        ]
        self._held.update(f"{item.index}:{item.job_id}" for item in claimed)
        return claimed

    @override
    async def finish(
        self, job_id: str, index: int, entry: bytes, *, is_error: bool, tokens: int | None = None
    ) -> Job | None:
        """Replace a claimed input with its outcome.

        Parameters
        ----------
        job_id : str
            Id of the job.
        index : int
            Position of the input.
        entry : bytes
            JSON for the ``data`` list.
        is_error : bool
            Whether the input failed.
        tokens : int | None
            Tokens of the input, if the model counts them.

        Returns
        -------
        Job | None
            The new state, or ``None`` if the input is not there any more.
        """
        counter = "failed" if is_error else "completed"
        fields = await self._run(
            _FINISH, job_id, index, entry, counter, "" if tokens is None else tokens, self._ttl_seconds
        )
        self._held.discard(f"{index}:{job_id}")
        return None if fields is None else _job(cast(list[bytes], fields))

    @override
    async def cancel(self, job_id: str) -> bool:
        """Drop the unfinished inputs of a job.

        Parameters
        ----------
        job_id : str
            Id of the job.

        Returns
        -------
        bool
            Whether there was something to cancel.
        """
        is_cancelled = await self._run(_CANCEL, job_id, self._ttl_seconds) == 1
        self._held = {member for member in self._held if member.partition(":")[2] != job_id}
        return is_cancelled

    @override
    async def count_unfinished(self) -> int:
        """Count the jobs of all servers that are queued or in progress.

        Returns
        -------
        int
            Number of jobs.
        """
        return cast(int, await self._run("return redis.call('SCARD', prefix .. 'unfinished')"))

    @override
    async def delete_expired(self) -> int:
        """Do nothing: Redis deletes expired jobs by itself.

        Returns
        -------
        int
            Always 0.
        """
        return 0

    @override
    async def close(self) -> None:
        """Return claimed inputs to the queue and close the connections."""
        if self._heartbeat is not None:
            _ = self._heartbeat.cancel()
            _ = await asyncio.gather(self._heartbeat, return_exceptions=True)
        try:
            _ = await self._run(_LEAVE, self._server)
        except (JobStoreUnavailableError, redis.RedisError) as exc:
            # The lease ends by itself, so nothing is lost.
            _logger.warning("job_store_unreachable", **exception_field(exc))
        finally:
            await self._claims.aclose()
            await self._redis.aclose()

    async def _run(self, script: str, *arguments: str | bytes | float, client: Redis | None = None) -> object:
        """Run a script.

        Parameters
        ----------
        script : str
            Lua code that follows :data:`_HEADER`.
        *arguments : str | bytes | float
            Its ``ARGV``.
        client : Redis | None
            Connections to use instead of those that repeat a failed command.

        Returns
        -------
        object
            Its answer.

        Raises
        ------
        JobStoreUnavailableError
            If Redis does not answer.
        """
        command = self._redis.register_script(_HEADER + script)
        try:
            return await command(keys=[self._prefix], args=arguments, client=client)
        except (redis.ConnectionError, redis.TimeoutError) as exc:
            raise JobStoreUnavailableError("The storage for background jobs does not answer; retry later.") from exc

    async def _renew(self) -> None:
        """Renew the lease until cancelled."""
        while True:
            await asyncio.sleep(self._lease_seconds / 5)
            try:
                _ = await self._run(_RENEW, self._server, self._lease_seconds)
            except (JobStoreUnavailableError, redis.RedisError) as exc:
                _logger.warning("job_store_unreachable", **exception_field(exc))


def _connect(url: str, connections: int, **options: object) -> Redis:
    """Prepare connections, which open when they are needed.

    Parameters
    ----------
    url : str
        Address of Redis.
    connections : int
        Most connections; when all are busy, an operation waits.
    **options : object
        Further options of a connection.

    Returns
    -------
    Redis
        Client that closes them.
    """
    pool = BlockingConnectionPool.from_url(
        url,
        max_connections=connections,
        timeout=None,
        socket_connect_timeout=_CONNECT_SECONDS,
        socket_timeout=_ANSWER_SECONDS,
        **options,
    )
    return Redis.from_pool(pool)


def _check(url: str) -> None:
    """Make sure that Redis can keep jobs, before the model is loaded.

    Parameters
    ----------
    url : str
        Address of Redis.

    Raises
    ------
    ValueError
        If it cannot.
    """
    try:
        client = redis.Redis.from_url(url, socket_connect_timeout=_CONNECT_SECONDS, socket_timeout=_ANSWER_SECONDS)
    except ValueError:
        # Without the reason, which may quote a part of the password.
        raise ValueError(
            "jobs_redis_url (--jobs-redis-url): expected a URL such as redis://localhost:6379/0."
        ) from None
    try:
        with client:
            memory = cast(dict[str, object], client.info("memory"))
    except (redis.RedisError, OSError) as exc:
        raise ValueError(f"Cannot use Redis for background jobs: {exc}") from exc
    policy = str(memory.get("maxmemory_policy", ""))
    if policy.startswith("allkeys"):
        _logger.warning(
            "jobs_may_be_evicted",
            policy=policy,
            hint="Redis deletes unfinished jobs when its memory is full; set maxmemory-policy to noeviction.",
        )


def _pairs(fields: Sequence[bytes]) -> dict[bytes, bytes]:
    """Read the answer of ``HGETALL`` in a script.

    Parameters
    ----------
    fields : Sequence[bytes]
        Names and values in turns.

    Returns
    -------
    dict[bytes, bytes]
        Values by name.
    """
    return dict(zip(fields[::2], fields[1::2], strict=True))


def _job(fields: Sequence[bytes]) -> Job:
    """Read the hash of a job.

    Parameters
    ----------
    fields : Sequence[bytes]
        Names and values in turns.

    Returns
    -------
    Job
        The job.
    """
    values = {name.decode(): value.decode() for name, value in _pairs(fields).items()}
    return Job(
        id=values["id"],
        client=values.get("client"),
        model=values["model"],
        status=JobStatus(values["status"]),
        total=int(values["total"]),
        completed=int(values["completed"]),
        failed=int(values["failed"]),
        created_at=float(values["created_at"]),
        finished_at=float(values["finished_at"]) if "finished_at" in values else None,
        tokens=int(values["tokens"]) if "tokens" in values else None,
    )
