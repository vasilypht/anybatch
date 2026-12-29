# HTTP API

The API follows the style of OpenAI's: `model` and `input` in, `data` out. It is not a drop-in
replacement for it.

| Endpoint | |
|---|---|
| `POST /v1/<task>` | Runs the model. The task comes from the model: `detect`, `ocr`, `transcribe`, `classify`, … |
| `GET /v1/jobs/<id>`, `POST /v1/jobs/<id>/cancel` | [Background jobs](background-jobs.md), if the server accepts them |
| `GET /v1/models` | The served model, with its `task` |
| `GET /health` | 200 while requests are accepted, 503 while the server stops |
| `GET /metrics` | [Prometheus metrics](production.md#metrics) |
| `GET /docs`, `GET /redoc`, `GET /openapi.json` | Documentation generated from the types of the model; off with `--no-docs` |
| `GET /playground` | A page for trying the model in a browser; off with `--no-docs` or `--no-playground` |

## Request

A request is JSON or a file upload. Both carry the same things:

| | JSON | Upload (`multipart/form-data`) |
|---|---|---|
| Inputs | `input` | files in the field `file` |
| Name of the model, optional | `model` | field `model` |
| Parameters of the model | any other key | any other field |

An unknown parameter is an error, not ignored. So is a `model` other than the served one.

<div class="tabs" markdown>

```bash title="File"
curl localhost:8000/v1/detect -F file=@photo.jpg -F conf=0.4
```

```bash title="JSON"
curl localhost:8000/v1/classify -H "Content-Type: application/json" \
  -d '{"input": [5.1, 3.5, 1.4, 0.2], "top_k": 2}'
```

</div>

**Images** are JPEG, PNG, WebP, BMP, TIFF, or GIF, of up to 50 megapixels. In JSON they are base64,
with or without a `data:` prefix. URLs are not supported. The EXIF rotation is applied, so
coordinates refer to the image as people see it.

**Lists in a form** are written as JSON: `-F 'classes=[0,5]'`.

**Several inputs** go into one request as a list, or as several files:

```bash
curl localhost:8000/v1/ocr -F file=@page1.jpg -F file=@page2.jpg
```

**Parts of an image** go into `regions`, as boxes `[x1, y1, x2, y2]` in pixels. A model that takes images
handles each as an image of its own, and `data` has one entry per box, in the same order:

```bash
curl localhost:8000/v1/ocr -F file=@photo.jpg -F 'regions=[[40,60,300,120],[320,60,610,118.5]]'
```

- The results are the same as for files cut out by the client, but the photo is sent and decoded once.
- Coordinates in a result count from the corner of its part, not of the photo.
- Boxes are rounded outwards and clipped to the image. One that lies outside of it is an error.
- Each part counts as an input in `usage` and for `--max-pending`.
- A request with `regions` has one image and cannot be a background job.

If one row is itself a list, `[1, 2]` is one input and `[[1, 2], [3, 4]]` are two.

> [!NOTE]
> Inputs of one request share the parameters and succeed or fail together, except in a
> [background job](background-jobs.md).

**Rerankers** also take `query` and `documents` in place of `input`, and then answer with `results` in
place of `data`, as Cohere and Jina do: see [presets](presets.md#rerank).

**API keys**, if the server has them, are sent as `Authorization: Bearer <key>`.

## Response

```json
{
  "id": "classify-97dc52ee48c648888bb3ef6423e38b2a",
  "object": "list",
  "created": 1798198709,
  "model": "iris",
  "data": [
    {
      "index": 0, "object": "classification", "label": "setosa", "label_id": 0, "score": 0.9817,
      "top": [
        {"label": "setosa", "label_id": 0, "score": 0.9817},
        {"label": "versicolor", "label_id": 1, "score": 0.0183}
      ]
    }
  ],
  "usage": {"inputs": 1},
  "timings": {"decode_ms": 0.0, "queue_ms": 0.13, "infer_ms": 16.12, "total_ms": 17.46}
}
```

| Field | |
|---|---|
| `id` | Id of the request, also in the server's log |
| `created` | Unix time in seconds |
| `data` | One entry per input, in order. `index` and `object` are always there, the rest depends on the model: see [presets](presets.md) |
| `usage.inputs` | Number of inputs processed: images, texts, or rows |
| `usage.prompt_tokens`, `usage.total_tokens` | Tokens the model read. Only for models that count them, such as [embeddings](presets.md#embeddings), [rerankers](presets.md#rerank), and [BERT](presets.md#transformers) |
| `timings` | Where the time went, in milliseconds |

```mermaid
flowchart LR
    request["request"] --> decode["decode_ms<br/>decoding"]
    decode --> queue["queue_ms<br/>wait for a batch"]
    queue --> infer["infer_ms<br/>run of the batch"]
    infer --> response["response"]
```

In `timings`, `decode_ms` is the decoding of the inputs, `queue_ms` the wait for a batch, and
`infer_ms` the run time of the batches the request was in. The last two are summed over the stages of
the model. A batch counts in full for every request in it, and inputs of one request are handled at
the same time, so the parts do not add up to `total_ms`.

A model that calls models on other servers also has `remote_ms`, the wait for each of them:
`{"find": 48.2, "read": 95.7}`. Calls made at the same time count once.

## Errors

```json
{"error": {"message": "Invalid parameters: min_len: Extra inputs are not permitted", "type": "invalid_request_error", "code": 400}}
```

| Status | `type` | When | What to do |
|---|---|---|---|
| 400 | `invalid_request_error` | Unreadable input, wrong parameter, or more inputs than `--max-pending` | Fix the request |
| 401 | `invalid_request_error` | Missing or wrong API key | Send a valid key |
| 404 | `invalid_request_error` | Another `model`, an endpoint this model does not have, or an unknown job | Check `GET /v1/models` |
| 413 | `invalid_request_error` | The body is larger than `--max-body-mb` | Send less at once |
| 429 | `rate_limit_error` | The queue is full, or there is no room for a new background job | Retry after the seconds in `Retry-After` |
| 500 | `server_error` | The model failed | Look up the request id from the message in the log |
| 503 | `server_error` | The server is stopping, or the storage for background jobs or another server that the model calls does not answer | Retry |
| 504 | `timeout_error` | The request took longer than `--timeout` | Retry, or raise the limit |

If one of several inputs is wrong, the message says which: `input[1]: Input should be a valid string`.

When a client disconnects, the work it still has in the queue is dropped.
