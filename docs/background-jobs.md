# Background jobs

A background job is a request nobody waits for, such as an archive of scans. The server answers at
once with an id, computes the inputs when other requests leave room, and keeps the results until they
expire. Jobs survive a restart.

They are off until the server has a directory for them:

```bash
anybatch serve easyocr --langs ru,en --jobs-dir ./jobs
```

Several servers can share their jobs [in Redis](#several-servers) instead.

## Create a job

Add `background=true` to an [ordinary request](http-api.md#request), as a form field or a JSON key:

<div class="tabs" markdown>

```bash title="curl"
curl localhost:8000/v1/ocr -F file=@page1.jpg -F file=@page2.jpg -F background=true
```

```python title="Python"
job = client.submit("ocr", ["page1.jpg", "page2.jpg"])
```

</div>

The answer has the status 202 and the id of the job:

```json
{
  "id": "ocr-2541f63c1b5d40d49216de6905ef76e9", "object": "job",
  "created": 1798200304, "finished": null, "model": "easyocr",
  "status": "queued", "progress": {"total": 2, "completed": 0, "failed": 0}
}
```

> [!TIP]
> `--max-body-mb` limits the size of one request here too. Split a larger archive into several jobs.

## Get the results

<div class="tabs" markdown>

```bash title="curl"
curl localhost:8000/v1/jobs/ocr-2541f63c1b5d40d49216de6905ef76e9
```

```python title="Python"
outcome = job.wait()
outcome.results  # one per input, None where it failed
outcome.errors
```

</div>

```mermaid
stateDiagram-v2
    direction LR
    [*] --> queued
    queued --> in_progress
    in_progress --> completed: a result
    in_progress --> failed: only errors
    queued --> cancelled
    in_progress --> cancelled
```

| `status` | |
|---|---|
| `queued` | Not started |
| `in_progress` | Some inputs are being computed; see `progress` |
| `completed` | Finished, and at least one input has a result |
| `failed` | Every input failed |
| `cancelled` | Stopped by the client |

A finished job also has `data` and `usage`, as in an [ordinary response](http-api.md#response). Unlike
there, inputs fail one by one: a bad one has an `error` in place of its result.

```json
{
  "id": "ocr-2541f63c1b5d40d49216de6905ef76e9", "object": "job",
  "created": 1798200304, "finished": 1798200304, "model": "ToyOcr",
  "status": "completed", "progress": {"total": 2, "completed": 1, "failed": 1},
  "data": [
    {"index": 0, "object": "ocr", "text": "MILK\nBREAD", "lines": ["MILK", "BREAD"]},
    {"index": 1, "object": "ocr", "error": {"message": "Input should be a valid string", "type": "invalid_request_error", "code": 400}}
  ],
  "usage": {"inputs": 1}
}
```

> [!IMPORTANT]
> Check `progress.failed` even if the job is `completed`.

To stop a job, send `POST /v1/jobs/<id>/cancel`. Results computed before stay available.

The [Python client](https://vasilypht.github.io/anybatch/python-client/#background-jobs) has `job.cancel()` for it.

With [separate API keys](production.md#api-keys), clients see only their own jobs. An unknown, expired,
or foreign id is answered with 404.

## Options

| Option | Default | |
|---|---|---|
| `--jobs-dir` | none | Directory for the jobs; turns them on |
| `--jobs-redis-url` | none | Instead of `--jobs-dir`: keeps the jobs in [Redis](#several-servers) |
| `--jobs-ttl-hours` | 24 | How long a finished job is kept |
| `--jobs-max-mb` | 10240 | Inputs of unfinished jobs; above that, new jobs get a 429 |
| `--jobs-concurrency` | two full batches | Most inputs of jobs computed at a time |
| `--jobs-rpm` | no limit | Most inputs of jobs started per minute, evenly |

Like [all options](production.md#configuration), they can also be set by variables, such as
`ANYBATCH_JOBS_DIR=/data/jobs`, or in YAML.

## Effect on other requests

Other requests go first. Jobs get the places they leave free in a batch, and the whole model while
there are none. Under constant full load, jobs wait. An ordinary request may still have to wait for a
batch of a job that is already running, and shares its own batch with jobs.

- **Other requests became too slow:** lower `--jobs-concurrency`. Batches with jobs get shorter, and
  the jobs take longer.
- **Something else needs the same GPU:** set `--jobs-rpm`, which leaves the hardware idle in between.

`--max-pending` and `--timeout` do not apply to jobs.

## Storage

Without Redis, jobs are in a SQLite file in `--jobs-dir`, readable only by the user of the server.

- An input is deleted once it is computed, and a finished job with its results after
  `--jobs-ttl-hours`.
- After a restart, unfinished jobs continue, and finished inputs are not repeated. An input during
  which the server stopped three times is given up with an error.
- In a container, put the directory on a volume.

> [!IMPORTANT]
> Give every server its own directory. Only the server that accepted a job knows it, so behind a load
> balancer a client must reach the same server again, unless the jobs are [in Redis](#several-servers).

## Several servers

With the jobs in Redis, every server works on all of them and answers for all of them, so they can
stand behind a load balancer:

```bash
pip install 'anybatch[redis]'
export ANYBATCH_JOBS_REDIS_URL=redis://:password@redis.internal:6379/0
anybatch serve easyocr --langs ru,en
```

Use `rediss://` for TLS.

> [!WARNING]
> Set the address as a variable when it has a password: a command line is visible to other users of the
> machine, and a YAML file with a password is refused.

- **Which servers share jobs:** those with the same model name, `--served-model-name`. Start them
  with the same model, options, and [API keys](production.md#api-keys). Servers of other models can
  use the same Redis.
- **A server crashes:** after 30 seconds the others take over what it was computing. An orderly stop
  hands it over at once.
- **Redis is away:** requests about jobs are answered with 503, and ordinary requests work as usual.
  Computed results are kept and stored when it is back.
- **Limits:** `--jobs-max-mb` applies to all servers together, `--jobs-concurrency` and `--jobs-rpm`
  to each one. `anybatch:jobs_unfinished` counts the jobs of all servers, so do not add it up.

Three settings of Redis matter:

- **Memory.** Redis keeps the inputs in memory, unlike SQLite. Set `--jobs-max-mb` well below the
  memory it has, with room for the results.
- **`maxmemory-policy noeviction`**, the default. With an `allkeys-…` policy, a full Redis would
  delete unfinished jobs; the server warns about it at the start.
- **`appendonly yes`**, if jobs have to survive a crash of Redis. It then loses the last second at
  most, and otherwise everything since the last snapshot.

Redis Cluster is not supported. SQLite is a little faster on one machine: a LightGBM model computed
3170 inputs of a job per second with it, and 2570 with Redis. For slower models there is no difference
to notice.
