# Running in production

One process serves one model on one port:

```bash
anybatch serve my_model.py:Ocr --host 0.0.0.0 --port 8000 --api-keys-file clients.keys
```

Before opening a server to a network:

- Put a proxy with TLS in front of it. The server speaks plain HTTP and listens on `127.0.0.1` by
  default.
- Set [API keys](#api-keys). Without them the API is open.
- Keep `/health`, `/metrics`, `/docs`, and `/playground` internal. Keys protect only `/v1`.
- Serve only model files you trust. A model file is code.

## Options

| Option | Default | |
|---|---|---|
| `--config` | none | [YAML file](#configuration) with these settings |
| `--host` | `127.0.0.1` | Address to listen on; `0.0.0.0` for all |
| `--port` | 8000 | Port to listen on |
| `--served-model-name` | from the model | Name in the API |
| `--api-key` | none | One key for all clients |
| `--api-keys-file` | none | A key for each client |
| `--max-batch-size` | from the model | `N` for all stages, or `STAGE=N` for one; repeatable |
| `--max-wait-ms` | from the model | The same for the wait of an idle model |
| `--max-pending` | 256 | Unfinished inputs before the server answers 429 |
| `--timeout` | 60 | Seconds before the server answers 504, waiting included |
| `--max-decoded` | 64, or two full batches if that is more | Decoded images in memory; the others wait compressed |
| `--max-body-mb` | 64 | Largest request |
| `--cpu-workers` | number of cores | Threads for decoding, preprocessing, and postprocessing |
| `--no-playground` | | Turns off the page at `/playground` |
| `--playground-examples` | none | Directory with [inputs to offer](getting-started.md#examples-on-the-page) on that page; readable without a key |
| `--log-level` | `info` | `debug`, `info`, `warning`, or `error` |
| `--log-format` | `json` | `json`, or `console` for people |
| `--access-log-sample` | 0.01 | Share of successful requests to log |
| `--slow-request-ms` | 1000 | Requests at least this slow are always logged |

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

The two options exclude each other: move a shared key into the file.

## Logs

Logs go to stdout, one JSON object per line:

```json
{"request_id": "ocr-62bef6136fb4454caa0d09e7806f3292", "model": "ToyOcr", "status": 200, "inputs": 1, "decode_ms": 0.0, "queue_ms": 10.78, "infer_ms": 0.76, "total_ms": 13.5, "client": "mobile-app", "event": "request_finished", "level": "info", "ts": "2026-12-25T11:38:29.473049Z"}
```

| `event` | |
|---|---|
| `settings_from_environment` | The `ANYBATCH_*` variables in use, by name |
| `unknown_environment_variables` | Variables that look like settings but are none, such as typos |
| `model_options_ignored` | `ab.serve` got a ready model, so its options from variables and YAML have no effect |
| `model_loaded` | The server is about to accept requests; has the stages and the loading time |
| `request_finished` | A finished request. Failed and slow ones are always logged, others are sampled |
| `request_failed` | The model failed (500); `exception` has the stack |
| `job_finished` | A background job reached its end; has its status and the number of failed inputs |
| `job_input_failed` | The model failed on an input of a job |
| `batch_split` | A batch failed and is retried in halves to find the input at fault |
| `batch_finished` | Every batch, only at the level `debug` |
| `drain_timeout` | Requests were still unfinished when the time to stop ran out |
| `engine_stopped` | The model has stopped |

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
| `anybatch:jobs_unfinished` | gauge | Background jobs that are queued or in progress |
| `anybatch:queue_seconds` | histogram, by `stage` | Wait of an item for its batch |
| `anybatch:infer_seconds` | histogram, by `stage` | Run time of a batch |
| `anybatch:batch_size` | histogram, by `stage` | Items in a batch |

On Linux there are also the `process_*` metrics for CPU time and memory.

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

## Starting and stopping

The port opens only after the model has loaded, so `GET /health` works as a readiness check: no
answer means loading, 200 means ready.

On SIGTERM or Ctrl+C the server takes no new connections, finishes the requests it has, and then
exits.

## Scaling

HTTP is handled on one CPU core. With a light model, such as gradient boosting, that core is the
limit, not the model. Start several copies on different ports behind a load balancer: on 2 cores, two
copies answered twice as many requests as one. Sending several rows in one request helps even more.

Each copy loads the model and has its own queue, limits, and metrics. To use several GPUs, start one
copy for each, for example with `--device cuda:1` for the presets that have this option.
