# Running in production

One server runs one model on one port:

```bash
anybatch serve my_model.py:Ocr --host 0.0.0.0 --port 8000 --api-keys-file clients.keys
```

> [!WARNING]
> Before opening a server to a network:
>
> - Put a proxy with TLS in front of it. The server speaks plain HTTP and listens on `127.0.0.1` by
>   default.
> - Set [API keys](#api-keys). Without them the API is open.
> - Keep `/health` and `/metrics` internal. Keys protect only `/v1`.
> - Turn off `/docs` and `/playground` with `--no-docs` if clients do not need them; they are open to
>   everyone who can reach the server.
> - Serve only model files you trust. A model file is code.

A [file for Docker Compose](docker.md#for-production) does all of this at once.

## Options

| Option | Default | |
|---|---|---|
| `--config` | none | [YAML file](#configuration) with these settings |
| `--host` | `127.0.0.1` | Address to listen on; `0.0.0.0` for all |
| `--port` | 8000 | Port to listen on |
| `--engine` | `thread` | `process` gives the model a process of its own. See [Scaling](#several-api-servers) |
| `--api-server-count` | 1 | Processes for HTTP, in front of one model; more than one implies `--engine process` |
| `--served-model-name` | from the model | Name in the API |
| `--api-key` | none | One key for all clients |
| `--api-keys-file` | none | A key for each client |
| `--max-batch-size` | from the model | `N` for all stages, or `STAGE=N` for one; repeatable |
| `--max-wait-ms` | from the model | The same for the wait of an idle model |
| `--prepare-ahead`, `--no-prepare-ahead` | on for `yolo` and `timm` | Prepare the next batch [while the GPU computes the current one](batching.md#preparing-batches-ahead) |
| `--max-pending` | 256 | Unfinished inputs before the server answers 429 |
| `--timeout` | 60 | Seconds before the server answers 504, waiting included |
| `--max-decoded` | 64, or two full batches if that is more | Decoded images in memory; the others wait compressed |
| `--max-body-mb` | 64 | Largest request |
| `--cpu-workers` | number of cores | Threads for decoding, preprocessing, and postprocessing |
| `--no-docs` | | Turns off `/docs`, `/redoc`, `/openapi.json`, and `/playground`, which is built from that document |
| `--no-playground` | | Turns off only the page at `/playground` |
| `--playground-examples` | none | Directory with [inputs to offer](getting-started.md#examples-on-the-page) on that page; readable without a key |
| `--log-level` | `info` | `debug`, `info`, `warning`, or `error` |
| `--log-format` | `console` | `console` for people, or `json` for programs that [collect logs](#logs) |
| `--access-log-sample` | 0.01 | Share of successful requests to log |
| `--slow-request-ms` | 1000 | Requests at least this slow are always logged |
| `--otlp-traces-endpoint` | off | Send a [trace](#tracing) of each request to this OpenTelemetry URL |

The options `--jobs-…` are described in [Background jobs](background-jobs.md#options). Every other
option goes to the model: `--weights best.pt` is the argument `weights` of a
[preset](presets.md) or of [your class](writing-models.md#options). How to choose the limits is
described in [Batching and tuning](batching.md#tuning).

## Configuration

An option has the same name everywhere:

| | Server | Model |
|---|---|---|
| Command line | `--max-pending 512` | `--weights best.pt` |
| Variable | `ANYBATCH_MAX_PENDING=512` | `ANYBATCH_MODEL_WEIGHTS=best.pt` |
| YAML | `max_pending: 512` | `weights: best.pt` under `options` |
| [Python](writing-models.md#serve-it-from-python) | `ab.serve(Ocr, max_pending=512)` | the default in the class |

If an option is given in several places, the command line wins over variables, variables over YAML, and
YAML over Python. So an image can carry a file with its settings, and a variable changes one of them:

```bash
docker run -e ANYBATCH_CONFIG=/app/config.yaml -e ANYBATCH_HOST=0.0.0.0 -e ANYBATCH_MAX_PENDING=1024 my-image
```

```yaml
# config.yaml
model: my_model.py:Ocr
max_pending: 512
stages:
  detect: {max_batch_size: 4}
  recognize: {max_batch_size: 64, max_wait_ms: 5}
options:
  weights: /models/best.pt
  langs: [ru, en]
```

- **The model** is `ANYBATCH_MODEL`, or `model` in YAML. `ab.serve(Ocr)` ignores both: its model is in
  the code.
- **Limits of stages** in a variable: `ANYBATCH_MAX_BATCH_SIZE="detect=4 recognize=64"`, or one number for
  all stages.
- **Lists** in a variable are separated by commas; nested values are JSON.
- **Relative paths** start at the working directory, not at the YAML file.
- **An empty variable** counts as not set, except for API keys, where it is an error.
- **Mistakes** stop the start: an unknown key in YAML, an unknown option of the model, or a wrong value.
  An unknown `ANYBATCH_*` variable is only logged, as `unknown_environment_variables`.
- **API keys** are not accepted in YAML. Use `ANYBATCH_API_KEY` or a [key file](#api-keys).
- **In Kubernetes** a service named `anybatch` puts variables such as `ANYBATCH_PORT=tcp://10.0.0.1:80` into
  every pod. They are ignored.

At the start, `settings_from_environment` in the log lists the variables that were used, without their
values.

## API keys

`--api-key` sets one key for everybody. To tell clients apart and to revoke a key without a restart,
list them in a file, one `name: key` per line. Empty lines and lines that start with `#` are skipped:

```bash
echo "mobile-app: $(openssl rand -hex 32)" >> clients.keys
echo "billing: $(openssl rand -hex 32)" >> clients.keys
chmod 600 clients.keys

anybatch serve yolo11n.pt --api-keys-file clients.keys
```

The file is read again when it changes, and an edit applies from the next request on.

- **Revoke a key:** delete its line.
- **Replace a key:** add a second line with the same name, switch the client, delete the old line.
- **After an edit,** the next request logs `api_keys_reloaded` with the names of the clients. If the
  file has a mistake, it logs `api_keys_not_reloaded` with the number of the line, and the previous
  keys stay valid.

> [!NOTE]
> The two options exclude each other: move a shared key into the file.

## Logs

Logs go to stdout. By default they are for people, with the local time, and with colors in a terminal
unless `NO_COLOR` is set:

```text
2026-12-25 11:38:29 [info     ] request_finished               request_id=ocr-62bef6136fb4454caa0d09e7806f3292 model=ToyOcr status=200 inputs=1 decode_ms=0.0 queue_ms=10.78 infer_ms=0.76 total_ms=13.5 client=mobile-app
```

In production, turn on JSON with `--log-format json`, `ANYBATCH_LOG_FORMAT=json`, or
`log_format: json` in YAML. Each line is then one object, with the time in UTC, which Loki,
Elasticsearch, and `jq` can read:

```json
{"request_id": "ocr-62bef6136fb4454caa0d09e7806f3292", "model": "ToyOcr", "status": 200, "inputs": 1, "decode_ms": 0.0, "queue_ms": 10.78, "infer_ms": 0.76, "total_ms": 13.5, "client": "mobile-app", "event": "request_finished", "level": "info", "ts": "2026-12-25T11:38:29.473049Z"}
```

| `event` | |
|---|---|
| `settings_from_environment` | The `ANYBATCH_*` variables in use, by name |
| `unknown_environment_variables` | Variables that look like settings but are none, such as typos |
| `preset_chosen` | The model was given as a file or a folder; has the preset that was chosen and the reason |
| `model_options_ignored` | `ab.serve` got a ready model, so its options from variables and YAML have no effect |
| `model_loaded` | The server is about to accept requests; has the stages, their batch limits, whether batches are prepared ahead, and the loading time |
| `server_started` | With `--engine process`: all API servers accept connections; has the address |
| `request_finished` | A finished request. Failed and slow ones are always logged, others are sampled |
| `request_failed` | The model failed (500); `exception` has the stack |
| `job_finished` | A background job reached its end; has its status and the number of failed inputs |
| `job_input_failed` | The model failed on an input of a job |
| `job_store_unreachable`, `job_store_failed` | The storage for background jobs did not answer or failed; the server tries again by itself |
| `batch_split` | A batch failed and is retried in halves to find the input at fault |
| `batch_finished` | Every batch, only at the level `debug` |
| `drain_timeout` | Requests were still unfinished when the time to stop ran out |
| `engine_stopped` | The model has stopped |
| `startup_failed`, `port_not_available` | With `--engine process`: why the server did not start |
| `api_server_exited`, `engine_lost` | With `--engine process`: one of the processes ended, so the server stops |

`client` is the name from the key file, or `shared` for `--api-key`.

Inputs, results, and keys are never logged. [Background jobs](background-jobs.md#storage) keep inputs
and results on disk for a while. Messages of exceptions may quote an input, so they
appear only with `--log-level debug`; the types and the stack are always there. `print` and the
logs of your own model are up to you.

## Metrics

`GET /metrics` serves Prometheus metrics:

| Metric | Type | |
|---|---|---|
| `anybatch:requests_total` | counter, by `status` | Finished requests |
| `anybatch:inputs_total` | counter | Inputs with a result, those of background jobs included |
| `anybatch:prompt_tokens_total` | counter | Tokens of those inputs, if the model counts them |
| `anybatch:request_duration_seconds` | histogram | Total time of a request |
| `anybatch:decode_seconds` | histogram | Decoding time of a request |
| `anybatch:requests_waiting` | gauge | Requests none of whose items has reached the model |
| `anybatch:requests_running` | gauge | Requests that have reached the model |
| `anybatch:jobs_unfinished` | gauge | Background jobs that are queued or in progress; with Redis, those of all servers |
| `anybatch:queue_seconds` | histogram, by `stage` | Wait of an item for its batch |
| `anybatch:infer_seconds` | histogram, by `stage` | Run time of a batch, without the time when the previous one was still running |
| `anybatch:batch_size` | histogram, by `stage` | Items in a batch |

On Linux there are also the `process_*` metrics for CPU time and memory. With `--engine process` they
are the sum over all processes; memory that the processes share is then counted more than once.

Queries to start with:

```promql
# mean batch size of each stage
sum by (stage) (rate(anybatch:batch_size_sum[5m]))
  / sum by (stage) (rate(anybatch:batch_size_count[5m]))

# share of the time the model is busy
sum by (instance) (rate(anybatch:infer_seconds_sum[5m]))

# requests rejected because the queue is full
sum(rate(anybatch:requests_total{status="429"}[5m]))
```

### Dashboard for Grafana

![The dashboard: requests per second, response time, batch size, and load of a server](images/grafana.png)

To see it with a server of its own, start
[examples/monitoring](https://github.com/vasilypht/anybatch/tree/main/examples/monitoring): a model for
embeddings, Prometheus, and Grafana in one [Compose](docker.md#docker-compose) file.

```bash
git clone https://github.com/vasilypht/anybatch && cd anybatch/examples/monitoring
docker compose up --detach --wait
```

Open <http://localhost:3000> and send some requests. If you have anybatch installed, its load generator can do that:

```bash
anybatch bench --input "How do I return an order?" --concurrency 1,8,32
```

- **Your own model:** change `image` and `command` in `compose.yaml`. For more servers, add services there and their
  addresses to `prometheus.yml`; the dashboard can show all of them or some.
- **With a Grafana you already have,** import
  [anybatch.json](https://github.com/vasilypht/anybatch/blob/main/examples/monitoring/grafana/anybatch.json) under
  **Dashboards > New > Import**, and let your Prometheus read `/metrics` of the servers.
- **How to read it:** when `Model busy` is near 100%, the model is the limit. When requests wait although the model is
  idle, look at the CPU: decoding or postprocessing takes the time.
  [Batching and tuning](batching.md#tuning) says what to change.

> [!WARNING]
> The example is for your own machine: Grafana lets everybody look, and its administrator is `admin` with the password
> `admin`. The ports are open only locally. Change this before others can reach it.

## Tracing

A trace shows where the time of one request went. The server sends traces to any collector that
speaks OTLP over HTTP, such as the OpenTelemetry Collector, Jaeger, or Grafana Tempo:

```bash
pip install 'anybatch[otel]'
anybatch serve model.py --otlp-traces-endpoint http://localhost:4318/v1/traces
```

```text
POST /v1/ocr            ├──────────────────────────────────┤
  decode                 ├───┤
  queue detect                ├──┤
  infer detect                   ├─────┤
  queue recognize                       ├──┤
  infer recognize                          ├────────┤
```

A stage has one `queue` and one `infer` for each batch that took items of the request, with the
number of these items and the size of the whole batch. A `traceparent` header puts the request into
the trace of the client. The logs of a traced request have its `trace_id`.

The rest is set by the standard variables of OpenTelemetry:

| Variable | |
|---|---|
| `OTEL_TRACES_SAMPLER`, `OTEL_TRACES_SAMPLER_ARG` | Which requests to trace; all by default |
| `OTEL_SERVICE_NAME` | Name of the service; the name of the model by default |
| `OTEL_RESOURCE_ATTRIBUTES` | More attributes, such as `deployment.environment.name=prod` |
| `OTEL_EXPORTER_OTLP_HEADERS` | Headers for the collector, such as a key |

**Trace a share of the requests under heavy load.** Making spans takes time in the API server. With
a LightGBM model, which is the worst case because it answers in about a millisecond, and 128
clients, tracing every request took the server from 3768 to 2079 requests per second, and tracing
1% to 3534:

```bash
export OTEL_TRACES_SAMPLER=parentbased_traceidratio OTEL_TRACES_SAMPLER_ARG=0.01
```

`parentbased` follows the decision of the client when it sends a `traceparent`.

- Requests never wait for the collector. When it is down or too slow, spans are dropped; a stopping
  server may take some seconds longer, because it tries to send the last ones.
- For a [background job](background-jobs.md), only the request that submits it is traced, not the
  work on its inputs.
- Spans have no inputs, results, or keys, and only the type of an exception.

## Telemetry of ONNX Runtime

ONNX Runtime 1.32 [sends telemetry](https://github.com/microsoft/onnxruntime/blob/main/docs/Privacy.md) to
Microsoft by default. anybatch turns it off: it sets `ORT_DISABLE_TELEMETRY=1` when it is imported, unless
the variable is already set. `ORT_DISABLE_TELEMETRY=0` turns the telemetry on again.

In a script of your own, import `anybatch` before `onnxruntime`, which reads the variable only once.

## Starting and stopping

The port opens only after the model has loaded, so `GET /health` works as a readiness check: no
answer means loading, 200 means ready.

On SIGTERM or Ctrl+C the server takes no new connections, finishes the requests it has, and then
exits.

### Under a long load

`yolo11n.pt` on a GPU was loaded for 25 minutes, and for 10 more with `--api-server-count 2`: 32 steady
clients, and for more than half of the time also bursts of 300 clients, broken files, clients that hung
up, and stalled uploads.

- All 957,293 answers to the steady clients had the objects expected for their photo.
- Broken requests got a 4xx, requests above `--max-pending` got a 429, and nothing got a 5xx.
- Throughput was the same before and after the trouble. The memory grew by 0.2 and 0.4 GB, to
  2.5 and 2.8 GB, mostly when the trouble began, and not after it. The memory of the GPU stopped growing
  within the first two minutes.
- Six stops with SIGTERM under the load of 64 clients took 0.3 to 0.7 seconds. Every accepted request
  was answered.

## Scaling

One process answers HTTP, forms the batches, and runs the model. Python then keeps most of the work
on one CPU core, and with a light model, such as gradient boosting, that core is the limit, not the
model.

### Several API servers

```bash
anybatch serve model.joblib --api-server-count 2
```

HTTP gets processes of its own, and the model stays in one process that serves all of them:

```mermaid
flowchart LR
    clients["clients"] --> port["port 8000"]
    port --> api1["API server 1"]
    port --> api2["API server 2"]
    api1 --> model["one process<br/>queue, batches, model"]
    api2 --> model
```

The weights are in memory once, and batches still form from the requests of all clients. The API,
background jobs, and limits such as `--max-pending` work as with one process, and `/metrics` shows
the totals of the server whichever process answers.

LightGBM with 200 iterations, one row per request, requests per second. The server had 3 CPU cores,
the load generator one more. The servers took turns; these are medians of six runs:

| Clients | 1 process | `--engine process` | 2 API servers | 2 copies |
|---|---:|---:|---:|---:|
| 1 | 981 | 799 | 793 | |
| 32 | 4437 | 4904 | 7351 | 5764 |
| 128 | 4111 | 4647 | 6894 | 8431 |

- **It helps** when `anybatch bench` shows about one busy CPU core. With a light model `model busy` may
  be high all the same: the time in which the model waits for the interpreter counts too.
- **It does not help** a single client: the way between the processes adds a few tenths of a
  millisecond. Models that keep the CPU busy themselves gain nothing either.
- With images most of the CPU time goes into decoding, which already uses several cores. A model that
  only decodes, resizes, and pauses like a GPU answered about 13% more requests with 32 clients.
- [`anybatch tune`](batching.md#tuning) finds the right number for your model. All requests pass
  through the process of the model, so at some point it becomes the limit: a third API server brought
  little on 3 cores.
- Each API server takes about 70 MB of memory. It does not import the model or its libraries.
- If one of the processes ends by itself, the others stop too and the exit status is 1, so let Docker,
  systemd, or Kubernetes restart the server.
- `ab.serve` has the same options, `engine="process"` and `api_server_count=2`. `ab.create_app` has
  not: there, the ASGI server owns the processes. Windows is not supported.

`--engine process` alone keeps one API server and moves the model out of its process. It gains less,
and its speed varied from run to run, from 3891 to 6535 with 128 clients. It is for models that spend
long in Python code of their own, which holds up everything else in the process: with one that
computes 20 ms at a time, `/health` answered in 0.1 ms under load instead of 10 ms.

### Several copies

For light models under heavy load, copies on different ports behind a load balancer go further,
because nothing is shared: their throughput grows with the number of cores. Each copy loads the model and has its own
queue, limits, and metrics. On a GPU they would divide the memory and form smaller batches. To use
several GPUs, start one copy for each, for example with `--device cuda:1` for the presets that have
this option.

For [background jobs](background-jobs.md#several-servers), the copies can share a Redis.

> [!TIP]
> Sending several rows in one request helps more than several API servers or copies.
