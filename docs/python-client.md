# anybatch-client

Python client for [anybatch](https://github.com/vasilypht/anybatch) servers: typed results, sync
and async. It installs nothing of the server.

```python
from anybatch_client import Client

with Client("http://localhost:8000") as client:
    result = client.detect("photo.jpg", conf=0.4)
    for detection in result.detections:
        print(detection.label, detection.score, detection.box)
```

```bash
pip install anybatch-client
```

## Methods

| Method | Input | Result |
|---|---|---|
| `detect` | image | `detections` with `label`, `score`, `box` |
| `segment` | image | the same, with a `mask` |
| `ocr` | image | `text`, and `lines` with `score` and `polygon` |
| `transcribe` | recording | `text`, `duration`, and `segments` with `start`, `end`, and `words` |
| `classify` | row, text, or file | `label`, `score`, `top` |
| `embeddings` | text | `embedding` |
| `ner` | text | `entities` with `label`, `score`, `text`, `start`, `end` |
| `rerank` | query and a list of texts | `results` with `index` and `relevance_score`, the best first |
| `predict` | row, text, or file | `output` |
| `infer(task, ...)` | row, text, or file | whatever your model returns |

A server runs one model, so one of them fits; `client.models()` shows the task.

**Files** are a `Path` or `bytes`. `detect`, `segment`, `ocr`, and `transcribe` always take a file, so there a
string is a path too. Elsewhere a string is text:

```python
client.classify(Path("cat.jpg"))
client.classify("What a great day")
client.classify({"age": 31, "city": "Kazan"})
```

**Several inputs** in one request go to the `_many` methods, which return a list:

```python
client.ocr_many(["page1.png", "page2.png"], min_score=0.5)
client.predict_many([[5.1, 3.5], [6.2, 2.9]])
```

**Parts of an image**, such as the objects a detector found, go with the image. It is sent and decoded once,
and each part gets a result as if it were an image of its own:

```python
boxes = [found.box for found in detector.detect("photo.jpg").detections]
reader.infer_regions("ocr", "photo.jpg", boxes, result_type=OcrResult)
```

**Several queries** for a reranker are requests of their own; sent at the same time, they share batches
on the server. As one request or a [background job](#background-jobs), they are objects:

```python
client.infer_many("rerank", [{"query": "...", "documents": ["...", "..."]}], result_type=RerankResult)
```

**Vectors** travel as base64, which is several times shorter than numbers in JSON; `embedding` is a
list of floats all the same. A model of your own that has no `encoding_format` parameter is asked for
numbers instead.

**Request details** are in `response`:

```python
result.response.id  # to find the request in the server's log
result.response.usage.inputs  # and prompt_tokens, if the model counts them
result.response.timings.queue_ms
```

## Background jobs

For a pile of files nobody waits for. The server has to run with `--jobs-dir` or `--jobs-redis-url`:

```python
job = client.submit("ocr", ["page1.png", "page2.png"], min_score=0.5)
outcome = job.wait()  # or wait(timeout=60)

outcome.results  # one OcrResult per input, None where it failed
outcome.errors  # {1: InputFailure(message="The input is not a readable image.", code=400)}
```

`job.id` is enough to find the job later, even from another program:

```python
job = client.job("ocr-5f0c...", result_type=OcrResult)
job.status, job.progress.completed
job.cancel()
```

One request is limited to 64 MB by default, so split a large archive into several jobs. If the
connection breaks while a job is being sent, it is not repeated: the server may have accepted it.

## Async

`AsyncClient` has the same methods. Requests sent at the same time share batches on the server:

```python
async with AsyncClient("http://localhost:8000") as client:
    results = await asyncio.gather(*(client.detect(path) for path in paths))
```

`Client` can be shared by threads, with the same effect.

## Your own task

`infer` calls `/v1/<task>`. Describe the fields to have them checked and typed:

```python
class Depth(Result):
    meters: list[list[float]]


client.infer("depth", Path("room.jpg"), result_type=Depth).meters
```

## Errors and retries

| Error | When |
|---|---|
| `BadRequestError` | wrong input or parameter |
| `AuthenticationError`, `PermissionDeniedError` | wrong `api_key`, or one without the right |
| `NotFoundError` | the server runs another task |
| `OverloadedError` | the queue is full |
| `ServerError` | the model failed, or the server timed out |
| `APIConnectionError`, `APITimeoutError` | no answer |
| `InvalidResponseError` | an answer that does not fit the method |

All derive from `ClientError`. Requests are repeated up to twice when the queue is full (429), the
server is stopping (503), or the connection breaks. Settings and their defaults:

```python
Client("http://localhost:8000", api_key=None, timeout=65, max_retries=2)
```
