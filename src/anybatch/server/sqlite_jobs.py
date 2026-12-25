"""Background jobs in a SQLite file, which needs no other service.

An input leaves the table ``inputs`` in the transaction that writes its
result, so client data is kept only as long as it is needed::

    jobs      one row per job, with counters
    inputs    waiting or claimed inputs; claimed = 1 while being computed
    results   JSON entries for "data"
"""

import asyncio
import json
import os
import sqlite3
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import override

from pydantic_core import to_json

from anybatch.server.jobs import Job, JobInput, JobStatus, JobStore, JobStoreFullError

_FILE_NAME = "jobs.sqlite3"
_SCHEMA_VERSION = 2
_SCHEMA = """
CREATE TABLE jobs (
    seq INTEGER PRIMARY KEY,
    id TEXT NOT NULL UNIQUE,
    client TEXT,
    model TEXT NOT NULL,
    params TEXT NOT NULL,
    status TEXT NOT NULL,
    total INTEGER NOT NULL,
    completed INTEGER NOT NULL DEFAULT 0,
    failed INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    finished_at REAL,
    tokens INTEGER
);
CREATE INDEX jobs_by_end ON jobs (finished_at);
CREATE TABLE inputs (
    job INTEGER NOT NULL REFERENCES jobs (seq) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    claimed INTEGER NOT NULL DEFAULT 0,
    attempts INTEGER NOT NULL DEFAULT 0,
    size INTEGER NOT NULL,
    raw NOT NULL,
    PRIMARY KEY (job, position)
);
CREATE INDEX inputs_by_turn ON inputs (claimed, position, job);
CREATE TABLE results (
    job INTEGER NOT NULL REFERENCES jobs (seq) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    entry BLOB NOT NULL,
    PRIMARY KEY (job, position)
) WITHOUT ROWID;
"""
_JOB_COLUMNS = "id, client, model, status, total, completed, failed, created_at, finished_at, tokens"


class SqliteJobStore(JobStore):
    """Jobs in one file, used by one server at a time.

    All statements run in one thread of their own, so a slow disk does not
    hold up the event loop.

    Parameters
    ----------
    directory : Path
        Where to keep the file; created if missing, readable only by the user
        that runs the server.
    model : str
        Served name of the model, stored with every job.
    ttl_seconds : float
        How long a finished job is kept.
    max_input_bytes : int
        Most bytes of unfinished inputs. Without a limit, clients could fill
        the disk.
    clock : Callable[[], float]
        Returns Unix time.

    Raises
    ------
    OSError
        If the directory cannot be used.
    ValueError
        If another server uses the directory, a different version of anybatch
        wrote it, or it has unfinished jobs for another model.
    """

    poll_seconds: float | None = None

    def __init__(
        self,
        directory: Path,
        model: str,
        *,
        ttl_seconds: float = 24 * 3600,
        max_input_bytes: int = 10 * 1024**3,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._model: str = model
        self._ttl_seconds: float = ttl_seconds
        self._max_input_bytes: int = max_input_bytes
        self._clock: Callable[[], float] = clock
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = directory / _FILE_NAME
        # SQLite would create the file with the permissions of the umask,
        # usually readable by everyone. Its other files copy this one's.
        os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
        try:
            # Opened here, used only in the store's thread from then on.
            self._database: sqlite3.Connection = sqlite3.connect(
                path, timeout=1, isolation_level=None, check_same_thread=False
            )
            try:
                self._input_bytes: int = self._open(directory)
            except BaseException:
                self._database.close()
                raise
        except sqlite3.OperationalError as exc:
            raise ValueError(f"Cannot use the jobs in {directory}, perhaps another server does: {exc}.") from exc
        except sqlite3.DatabaseError as exc:
            raise ValueError(f"{path} is not a file of anybatch: {exc}.") from exc
        self._thread: ThreadPoolExecutor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="anybatch-jobs")

    @override
    async def create(
        self, job_id: str, client: str | None, inputs: Sequence[object], params: Mapping[str, object]
    ) -> Job:
        """Store a new job; see :meth:`JobStore.create`.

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
        """
        return await self._call(lambda: self._create(job_id, client, inputs, params))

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
        return await self._call(lambda: self._get(job_id))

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
        query = "SELECT entry FROM results JOIN jobs ON job = seq WHERE id = ? ORDER BY position"
        return await self._call(lambda: [entry for (entry,) in self._database.execute(query, (job_id,))])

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
        return await self._call(lambda: self._claim(limit))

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
        return await self._call(lambda: self._finish(job_id, index, entry, is_error, tokens))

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
        return await self._call(lambda: self._cancel(job_id))

    @override
    async def count_unfinished(self) -> int:
        """Count the jobs that are queued or in progress.

        Returns
        -------
        int
            Number of jobs.
        """
        query = "SELECT count(*) FROM jobs WHERE finished_at IS NULL"
        return await self._call(lambda: self._database.execute(query).fetchone()[0])

    @override
    async def delete_expired(self) -> int:
        """Delete the jobs that finished too long ago.

        Returns
        -------
        int
            Number of deleted jobs.
        """
        return await self._call(self._delete_expired)

    @override
    async def close(self) -> None:
        """Return claimed inputs to the queue and close the file."""
        await self._call(self._close)
        self._thread.shutdown()

    # --- in the store's thread ---

    async def _call[T](self, operation: Callable[[], T]) -> T:
        """Run statements in the store's thread.

        Parameters
        ----------
        operation : Callable[[], T]
            Function that uses the database.

        Returns
        -------
        T
            Its result.
        """
        return await asyncio.get_running_loop().run_in_executor(self._thread, operation)

    @contextmanager
    def _transaction(self) -> Generator[None, None, None]:
        """Commit the statements of the block, or none of them.

        Yields
        ------
        None
            Nothing.
        """
        _ = self._database.execute("BEGIN IMMEDIATE")
        try:
            yield
            _ = self._database.execute("COMMIT")
        except BaseException:
            # A full disk may already have ended the transaction.
            if self._database.in_transaction:
                _ = self._database.execute("ROLLBACK")
            raise

    def _open(self, directory: Path) -> int:
        """Lock and check the file, and requeue what a crash left claimed.

        Parameters
        ----------
        directory : Path
            Named in error messages.

        Returns
        -------
        int
            Bytes of unfinished inputs.

        Raises
        ------
        ValueError
            If the file belongs to another version or model.
        """
        database = self._database
        # Exclusive: a second server on the same file would compute everything
        # twice. The operating system drops the lock when the process dies.
        for pragma in (
            "locking_mode = EXCLUSIVE",
            "auto_vacuum = INCREMENTAL",
            "journal_mode = WAL",
            "foreign_keys = ON",
            # Overwrite deleted inputs, which are client data. SQLite of Debian and
            # Ubuntu does it by default, but not that of Python installed by uv.
            "secure_delete = ON",
        ):
            _ = database.execute(f"PRAGMA {pragma}").fetchall()
        self._sync_commits(False)
        with self._transaction():
            (version,) = database.execute("PRAGMA user_version").fetchone()
            if version == 0:
                for statement in _SCHEMA.split(";"):
                    _ = database.execute(statement)
                _ = database.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            elif version == 1:
                _ = database.execute("ALTER TABLE jobs ADD COLUMN tokens INTEGER")
                _ = database.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
            elif version != _SCHEMA_VERSION:
                raise ValueError(f"The jobs in {directory} were written by another version of anybatch.")
            other = database.execute(
                "SELECT model FROM jobs WHERE finished_at IS NULL AND model != ? LIMIT 1", (self._model,)
            ).fetchone()
            if other is not None:
                raise ValueError(
                    f"{directory} has unfinished jobs for the model {other[0]!r}; "
                    + f"serve that model, or use another directory for {self._model!r}."
                )
            _ = database.execute("UPDATE inputs SET claimed = 0 WHERE claimed = 1")
            (size,) = database.execute("SELECT coalesce(sum(size), 0) FROM inputs").fetchone()
        return size

    def _sync_commits(self, is_on: bool) -> None:
        """Choose whether a commit waits until the disk has the data.

        A power failure can undo commits that did not wait. For a result that
        only means computing it again, and waiting for each would be slow.

        Parameters
        ----------
        is_on : bool
            Whether to wait.
        """
        _ = self._database.execute(f"PRAGMA synchronous = {'FULL' if is_on else 'NORMAL'}")

    def _create(self, job_id: str, client: str | None, inputs: Sequence[object], params: Mapping[str, object]) -> Job:
        """Insert a job with its inputs.

        Parameters
        ----------
        job_id : str
            Id of the job.
        client : str | None
            Who may see it.
        inputs : Sequence[object]
            ``bytes`` or JSON values.
        params : Mapping[str, object]
            Parameters.

        Returns
        -------
        Job
            The job.

        Raises
        ------
        JobStoreFullError
            If the inputs do not fit under the limit.
        """
        # Files are stored as blobs and JSON as text; the type tells them apart.
        stored = [raw if isinstance(raw, bytes) else json.dumps(raw, ensure_ascii=False) for raw in inputs]
        sizes = [len(raw if isinstance(raw, bytes) else raw.encode()) for raw in stored]
        size = sum(sizes)
        if self._input_bytes + size > self._max_input_bytes:
            raise JobStoreFullError("Too much background work is waiting; retry later.")
        job = Job(job_id, client, self._model, JobStatus.QUEUED, len(inputs), 0, 0, self._clock(), None)
        self._sync_commits(True)
        try:
            with self._transaction():
                seq = self._database.execute(
                    "INSERT INTO jobs (id, client, model, params, status, total, created_at) VALUES (?,?,?,?,?,?,?)",
                    (job.id, client, job.model, to_json(params).decode(), job.status, job.total, job.created_at),
                ).lastrowid
                _ = self._database.executemany(
                    "INSERT INTO inputs (job, position, size, raw) VALUES (?, ?, ?, ?)",
                    ((seq, position, *row) for position, row in enumerate(zip(sizes, stored, strict=True))),
                )
        finally:
            self._sync_commits(False)
        self._input_bytes += size
        return job

    def _get(self, job_id: str) -> Job | None:
        """Read the row of a job.

        Parameters
        ----------
        job_id : str
            Id of the job.

        Returns
        -------
        Job | None
            Its state, if it exists.
        """
        row = self._database.execute(f"SELECT {_JOB_COLUMNS} FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        identifier, client, model, status, *numbers = row
        return Job(identifier, client, model, JobStatus(status), *numbers)

    def _claim(self, limit: int) -> list[JobInput]:
        """Mark inputs as claimed and read them.

        Parameters
        ----------
        limit : int
            Most inputs to take.

        Returns
        -------
        list[JobInput]
            Claimed inputs.
        """
        with self._transaction():
            rows = self._database.execute(
                "SELECT job, position, id, raw, params, attempts FROM inputs JOIN jobs ON job = seq "
                + "WHERE claimed = 0 ORDER BY position, job LIMIT ?",
                (limit,),
            ).fetchall()
            _ = self._database.executemany(
                "UPDATE inputs SET claimed = 1, attempts = attempts + 1 WHERE job = ? AND position = ?",
                [row[:2] for row in rows],
            )
            _ = self._database.executemany(
                "UPDATE jobs SET status = ? WHERE seq = ? AND status = ?",
                [(JobStatus.IN_PROGRESS, job, JobStatus.QUEUED) for job in {row[0] for row in rows}],
            )
        return [
            JobInput(
                job_id, position, raw if isinstance(raw, bytes) else json.loads(raw), json.loads(params), attempts + 1
            )
            for _, position, job_id, raw, params, attempts in rows
        ]

    def _finish(self, job_id: str, index: int, entry: bytes, is_error: bool, tokens: int | None) -> Job | None:
        """Move an input to the results and count it.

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
            The new state, or ``None`` if the input is gone.
        """
        with self._transaction():
            found = self._database.execute(
                "SELECT seq, size FROM inputs JOIN jobs ON job = seq WHERE id = ? AND position = ?", (job_id, index)
            ).fetchone()
            if found is None:
                return None
            seq, size = found
            _ = self._database.execute("DELETE FROM inputs WHERE job = ? AND position = ?", (seq, index))
            _ = self._database.execute("INSERT INTO results VALUES (?, ?, ?)", (seq, index, entry))
            _ = self._database.execute(
                "UPDATE jobs SET completed = completed + ?, failed = failed + ? WHERE seq = ?",
                (not is_error, is_error, seq),
            )
            if tokens is not None:
                _ = self._database.execute(
                    "UPDATE jobs SET tokens = coalesce(tokens, 0) + ? WHERE seq = ?", (tokens, seq)
                )
            _ = self._database.execute(
                "UPDATE jobs SET finished_at = ?, status = CASE WHEN completed > 0 THEN ? ELSE ? END "
                + "WHERE seq = ? AND completed + failed = total",
                (self._clock(), JobStatus.COMPLETED, JobStatus.FAILED, seq),
            )
        self._input_bytes -= size
        return self._get(job_id)

    def _cancel(self, job_id: str) -> bool:
        """Delete the inputs of an unfinished job and close it.

        Parameters
        ----------
        job_id : str
            Id of the job.

        Returns
        -------
        bool
            Whether the job was unfinished.
        """
        with self._transaction():
            found = self._database.execute(
                "SELECT seq, (SELECT coalesce(sum(size), 0) FROM inputs WHERE job = seq) FROM jobs "
                + "WHERE id = ? AND finished_at IS NULL",
                (job_id,),
            ).fetchone()
            if found is None:
                return False
            seq, size = found
            _ = self._database.execute("DELETE FROM inputs WHERE job = ?", (seq,))
            _ = self._database.execute(
                "UPDATE jobs SET status = ?, finished_at = ? WHERE seq = ?", (JobStatus.CANCELLED, self._clock(), seq)
            )
        self._input_bytes -= size
        return True

    def _delete_expired(self) -> int:
        """Delete old jobs with their results and shrink the file.

        Returns
        -------
        int
            Number of deleted jobs.
        """
        with self._transaction():
            deleted = self._database.execute(
                "DELETE FROM jobs WHERE finished_at < ?", (self._clock() - self._ttl_seconds,)
            ).rowcount
        # At most 200 MB at a time, because claiming inputs has to wait. Then the
        # log is emptied: it still has the inputs deleted since the last time.
        _ = self._database.execute("PRAGMA incremental_vacuum(50000)").fetchall()
        _ = self._database.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        return deleted

    def _close(self) -> None:
        """Requeue claimed inputs and close the file.

        An orderly stop is not the input's fault, so it does not count as an
        attempt.
        """
        try:
            _ = self._database.execute("UPDATE inputs SET claimed = 0, attempts = attempts - 1 WHERE claimed = 1")
        finally:
            self._database.close()
