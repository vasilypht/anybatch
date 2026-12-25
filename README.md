<p align="center">
  <img src="https://raw.githubusercontent.com/vasilypht/anybatch/main/docs/images/banner.png" alt="anybatch: async dynamic batching for models that are not LLMs; the lines of three OCR requests are recognized in one batch" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-1f4ed8" alt="Python 3.12+">
  <a href="https://github.com/vasilypht/anybatch/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-1f4ed8" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/typing-Pyright-1f4ed8" alt="Typed, checked with Pyright">
  <img src="https://img.shields.io/badge/status-early%20development-eb6834" alt="Status: early development">
</p>

<p align="center">
  <a href="#features">Features</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#presets">Presets</a> ·
  <a href="#writing-a-model">Writing a model</a> ·
  <a href="#serving">Serving</a> ·
  <a href="#python-client">Python client</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="https://github.com/vasilypht/anybatch/blob/main/docs/README.md">Documentation</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="#development">Development</a>
</p>

vLLM made serving an LLM a one-line job: start a server, send it many requests, and it batches
them for you. OCR, detection, segmentation, image classifiers, and scikit-learn models rarely
get the same treatment. The usual answer is a FastAPI handler that calls the model for one
input at a time while the GPU sits mostly idle.

**anybatch** brings that experience to models that are not LLMs. You write a model as if it
served one request; the engine batches the calls of all requests in flight.

> [!NOTE]
> Early development. The engine, the HTTP server, and the presets work, but
> nothing has been measured on a GPU yet. What comes next is in the [roadmap](#roadmap).

## Documentation

| Page | Read it to |
|---|---|
| [Getting started](https://github.com/vasilypht/anybatch/blob/main/docs/getting-started.md) | install anybatch and send the first request |
| [Presets](https://github.com/vasilypht/anybatch/blob/main/docs/presets.md) | look up options, parameters, and responses of the ready-made models |
| [Writing a model](https://github.com/vasilypht/anybatch/blob/main/docs/writing-models.md) | serve a model of your own |
| [HTTP API](https://github.com/vasilypht/anybatch/blob/main/docs/http-api.md) | look up requests, responses, and errors |
| [Background jobs](https://github.com/vasilypht/anybatch/blob/main/docs/background-jobs.md) | process many inputs without waiting for the answer |
| [Running in production](https://github.com/vasilypht/anybatch/blob/main/docs/production.md) | set up API keys, logs, metrics, tracing, and scaling |
| [Batching and tuning](https://github.com/vasilypht/anybatch/blob/main/docs/batching.md) | understand batches, measure a server, and tune it |

## Features

- **Batches across requests, stage by stage.** An OCR model finds lines, then reads them. Each
  stage has its own queue, so lines of different pages are read together.
- **No waiting under load.** A batch is put together at the moment the model becomes free, so
  it grows with the load by itself. `max_wait_ms` matters only while the model is idle.
- **Fair queues.** Requests take turns inside a batch: a 500-line document does not hold back a
  5-line receipt.
- **One bad input fails one request.** A failed batch is split until the culprit is found; its
  neighbors get their results.
- **Limits built in.** A full queue rejects at once, slow requests time out, and the queued work
  of a cancelled request never reaches the model.
- **Background jobs.** Send a pile of scans, get an id at once, and collect the results later. Jobs
  use the time and the places in a batch that other requests leave free, and survive a restart.
- **An API you already know.** `model` and `input` in, `data` out, as in OpenAI's embeddings
  endpoint. Images go in as files or base64, and `/docs` shows the parameters of your model.
- **Made to be operated.** Prometheus metrics for every stage, one JSON log line per event, and
  no client data in the logs.
- **Any runtime.** The core does not import PyTorch. Whatever runs inside a Python method can be
  batched: PyTorch, ONNX Runtime, scikit-learn.

## Quick start

```bash
pip install "anybatch[yolo]"    # the extra is the name of the preset

anybatch serve yolo11n.pt                  # POST /v1/detect
anybatch serve yolo11n-seg.pt              # POST /v1/segment
anybatch serve easyocr --langs ru,en       # POST /v1/ocr
anybatch serve paddleocr --lang ru         # POST /v1/ocr
anybatch serve embeddings --weights intfloat/multilingual-e5-small   # POST /v1/embeddings
anybatch serve transformers --weights my-bert   # POST /v1/classify or /v1/ner
anybatch serve model.joblib                # POST /v1/classify or /v1/predict
anybatch serve model.onnx                  # YOLO as above, others POST /v1/predict
```

```bash
curl localhost:8000/v1/detect -F file=@photo.jpg -F conf=0.4
```

Each command serves one model on one port. Missing weights are downloaded on the first start.
See [presets](#presets) for their options.

To look around without any weights, serve the toy OCR model from the examples:

```bash
git clone https://github.com/vasilypht/anybatch && cd anybatch
uv sync && uv run anybatch serve examples/two_stages.py
```

```bash
curl localhost:8000/v1/ocr -H "Content-Type: application/json" \
  -d '{"input": "milk/bread/total 12.50", "min_length": 5}'
```

```json
{
  "id": "ocr-5f0c…", "object": "list", "created": 1798233342, "model": "ToyOcr",
  "data": [{"index": 0, "object": "ocr", "text": "BREAD\nTOTAL 12.50", "lines": ["BREAD", "TOTAL 12.50"]}],
  "usage": {"inputs": 1},
  "timings": {"decode_ms": 0.0, "queue_ms": 10.62, "infer_ms": 0.31, "total_ms": 11.84}
}
```

## Presets

| Preset | Serve | Endpoint | Request parameters |
|---|---|---|---|
| `yolo` | `yolo11n.pt`, `yolo11n-seg.pt`, `yolo11n-cls.pt`, or your `best.pt` | `/v1/detect`, `/v1/segment`, or `/v1/classify`, by the weights | `conf`, `iou`, `max_det`, `classes`, `mask_format`; `top_k` for classification |
| `easyocr` | `easyocr --langs ru,en` | `/v1/ocr` | `min_score`, `text_threshold`, `low_text`, `link_threshold` |
| `paddleocr` | `paddleocr --lang ru` | `/v1/ocr` | `min_score`, `box_thresh`, `unclip_ratio` |
| `timm` | `timm --weights resnet50.a1_in1k` | `/v1/classify` | `top_k` |
| `embeddings` | `embeddings --weights intfloat/multilingual-e5-small` | `/v1/embeddings` | `dimensions`, `encoding_format`, `prompt_name`, `truncate` |
| `transformers` | `transformers --weights dslim/bert-base-NER` | `/v1/classify` or `/v1/ner`, by the weights | `top_k` or `aggregation`; `truncate` |
| `sklearn` | `model.joblib` | `/v1/classify` or `/v1/predict`, by the model | `top_k` for classification |
| `onnx` | `model.onnx` | those of `yolo` for YOLO, else `/v1/predict` | those of `yolo` for YOLO, else none |

The packages of a preset are an extra with its name, such as `anybatch[yolo]`. Options, next to
those of `anybatch serve`:

- `yolo`: `--weights`, `--device`, `--imgsz`, `--half`
- `easyocr`: `--langs`, `--device`, `--model-dir`, `--canvas-size`
- `paddleocr`: `--lang`, `--size` (`tiny`, `small`, `medium`), `--device`, `--model-dir`
- `timm`: `--weights`, `--checkpoint`, `--labels`, `--device`, `--half`
- `embeddings`: `--weights`, `--device`, `--half`
- `transformers`: `--weights`, `--device`, `--half`
- `sklearn`: `--weights`, `--labels`
- `onnx`: `--weights`, `--device`, and `--imgsz` for YOLO with dynamic sizes

JPEG files are decoded with OpenCV, which comes with `yolo` and `easyocr`. Without it, as with
`timm` alone, Pillow reads the same pixels more slowly, and the server says so when it starts;
`pip install opencv-python-headless` helps.

Results are compared with the original libraries in [the tests](https://github.com/vasilypht/anybatch/tree/main/tests/integration):
requests that share a batch get what `ultralytics`, `easyocr`, `rapidocr`, `timm`, `sentence-transformers`,
`transformers`, `scikit-learn`, and ONNX Runtime return for them alone.

**Masks** come as polygons, one per visible part of an object, or as exact COCO RLE with
`mask_format=rle`.

**PaddleOCR** runs on ONNX Runtime through [RapidOCR](https://github.com/RapidAI/RapidOCR), without
PaddlePaddle. One model reads a group of languages: `--lang ru` knows Russian, Ukrainian, Belarusian,
and English. The small model for English, Chinese, and most European languages with the Latin alphabet
comes with the package; others are downloaded from ModelScope on the first start.

RapidOCR pads each line to the widest of its neighbors; anybatch pads to a width that does not depend on
them. So scores can differ from RapidOCR's by a few hundredths, and an unclear line can get another
character or space, as it does in RapidOCR itself when its batch size changes.

**Fine-tuned timm models** need the names of their classes:

```bash
anybatch serve timm --weights resnet50 --checkpoint best.pth --labels cat,dog    # or names.txt
```

**Embeddings** come from any text transformer that
[sentence-transformers](https://github.com/huggingface/sentence-transformers) loads: BERT, E5, BGE, and
others. OpenAI's client works with them too:

```python
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
client.embeddings.create(model="embeddings", input=["first text", "second text"])
```

A text over the limit of the model gets a 400 with both numbers; `truncate=true` cuts it instead. Some
models expect a prompt before the text, and `prompt_name` adds one that comes with the weights. E5
expects `query: ` or `passage: ` but does not declare them, so write them into the text yourself.

**BERT** and other models of [transformers](https://github.com/huggingface/transformers) trained to
classify texts or to find entities in them are served by the preset `transformers`. The weights decide
which of the two it is:

```bash
anybatch serve transformers --weights dslim/bert-base-NER
curl localhost:8000/v1/ner -H "Content-Type: application/json" -d '{"input": "Anna lives in Berlin"}'
```

**Tables** are sent as lists of values, or as objects if the model was trained on a data frame.
Pipelines work, and so do the scikit-learn classes of XGBoost, LightGBM, and CatBoost, once those
packages are installed:

```bash
curl localhost:8000/v1/classify -H "Content-Type: application/json" \
  -d '{"input": [{"age": 31, "city": "Kazan"}, {"age": 19, "city": "Moscow"}]}'
```

**ONNX.** A YOLO model exported by ultralytics answers like its `.pt` file. It needs both extras,
`anybatch[onnx,yolo]`, because boxes and masks are still computed by ultralytics (AGPL-3.0). Export it
with `dynamic=True`, and with `batch=16` as well if you use `nms=True`:

```bash
yolo export model=yolo11n.pt format=onnx dynamic=True
```

Without it, the file takes one image at a time. The server runs such files and warns at startup that
requests are not batched.

Any other ONNX model takes numbers and returns numbers. One input is one item without the batch axis:
a nested list, or an object if the model has several inputs. `/docs` shows what your model expects:

```bash
curl localhost:8000/v1/predict -H "Content-Type: application/json" \
  -d '{"input": [{"input_ids": [101, 7592, 102], "attention_mask": [1, 1, 1]}]}'
```

The first axis of every input and output must be the batch. Only items of equal shapes share a batch.
To run ONNX or PaddleOCR models on a GPU, replace the package `onnxruntime` with `onnxruntime-gpu`.

> [!IMPORTANT]
> The `yolo` preset uses [ultralytics](https://github.com/ultralytics/ultralytics), which is
> licensed under AGPL-3.0. It is installed only with the extra, and whoever serves YOLO models has
> to comply with that license or buy a commercial one.

## Benchmark

`anybatch bench` loads a running server and shows what the clients and the model experienced:

```bash
uv run anybatch bench photos/*.jpg --concurrency 1,8,32
```

| Column | What it tells |
|---|---|
| mean batch | Whether requests are batched at all |
| model busy | Near 100%: the model is the bottleneck. Lower: it waits for the CPU or for clients |
| CPU cores | What decoding and postprocessing cost the server |

To let it find the fastest options for your model, machine, and inputs, use
[`anybatch tune`](https://github.com/vasilypht/anybatch/blob/main/docs/batching.md#tuning):

```bash
uv run anybatch tune yolo11n.pt photos/*.jpg --clients 32
```

To compare a preset with the naive way, calling the library for each request, run this on a
machine with a GPU:

```bash
uv run --all-extras python benchmarks/compare.py yolo
uv run --all-extras python benchmarks/compare.py easyocr
uv run --all-extras python benchmarks/compare.py paddleocr
uv run --all-extras python benchmarks/compare.py embeddings
uv run --all-extras python benchmarks/compare.py transformers
```

By default a server handles HTTP on one CPU core. With a light model, such as gradient boosting,
that core is the limit, not the model. `--api-server-count 2` gives HTTP processes of its own in
front of one shared model: LightGBM went from 4111 to 6894 requests per second with 128 clients on 3
cores. [Scaling](https://github.com/vasilypht/anybatch/blob/main/docs/production.md#scaling)
compares this with several copies of the server. Sending several rows in one request helps even more.

There are no GPU results yet. On 2 CPU cores batching brings next to nothing for YOLO and EasyOCR,
because the cores are busy either way. PaddleOCR
gained nothing on 4 cores either.

Embeddings do gain on a CPU. With `multilingual-e5-small` on 4 cores and texts of 1 to 200 words, 32
clients got 135 requests per second, and 51 when the library was called for each request. A single
client got 44 instead of 55, because each text waits up to 5 ms for others to join its batch;
`--max-wait-ms 0` avoids that. A DistilBERT classifier behaved the same: 90 against 47
with 32 clients.

## Writing a model

The API has levels. Start at the simplest one that fits; the next one adds to it and changes
nothing you already wrote.

| Level | You write | Good for |
|---|---|---|
| 1. One stage | `load` and a batched `forward` | classifiers, scikit-learn, embeddings |
| 2. Request parameters | a `Params` class and `run` | a detector with a `conf` threshold per request |
| 3. Several stages | more `@batched` methods | OCR, detect-then-classify |
| 4. Your own task | `task = "depth"` and any result | everything else |

**One stage.** `forward` gets a list and returns one result per item:

```python
import joblib
import numpy as np

import anybatch as ab


type Row = list[float]


class Iris(ab.Model):
    task = "classify"

    def load(self) -> None:
        self.model = joblib.load("iris.joblib")

    @ab.batched(max_batch_size=256, max_wait_ms=0)
    def forward(self, rows: list[Row]) -> list[int]:
        return self.model.predict(np.asarray(rows)).tolist()
```

**Several stages, with parameters.** `run` handles one request and reads top to bottom;
`await self.detect(image)` joins a batch with other requests, `self.recognize.map(crops)` sends
several items at once, and `self.offload` keeps CPU work off the event loop:

```python
class OcrParams(ab.Params):
    min_score: float = 0.3


class Ocr(ab.Model):
    task = "ocr"

    @ab.batched(max_batch_size=8, key=image_shape)  # only equal shapes share a batch
    def detect(self, images: list[ab.Image]) -> list[Boxes]: ...

    @ab.batched(max_batch_size=64, key=width_bucket)
    def recognize(self, crops: list[ab.Image]) -> list[Line]: ...

    async def run(self, page: ab.Image, params: OcrParams) -> list[Line]:
        boxes = await self.detect(page)  # files and base64 arrive as RGB arrays
        crops = await self.offload(cut_out, page, boxes)
        lines = await self.recognize.map(crops)
        return [line for line in lines if line.score >= params.min_score]
```

The signatures say what the model takes: the first argument of `run` is one input and the second
its parameters; without `run`, one input is an item of the list in `forward`. `ab.Image` is decoded
for you; `str`, `list[float]`, or a pydantic model is checked, and a wrong input gets a clear 400.

The types can also go in brackets, `class Ocr(ab.Model[ab.Image, OcrParams])`. That is worth it if
you call `engine.infer(...)` from your own code and want a type checker to check the input. If the
brackets and the signatures contradict each other, the model does not start.

**Tokens.** If your model works with tokens, call `self.count_tokens(n)` in `run`, once per input. The
sum over the request appears in `usage`.

### Running it

Say the class `Iris` from above is in `my_model.py`. Add two lines and run the file:

```python
if __name__ == "__main__":
    ab.serve(Iris, port=8000)  # python my_model.py
```

You get the whole server: `POST /v1/classify`, batching, metrics, `/docs`, and the
[playground](#playground). The command line does the same without those lines:
`anybatch serve my_model.py:Iris`.

**As a FastAPI app**, to run it with any ASGI server or to add routes of your own:

```python
app = ab.create_app(Iris)  # uvicorn my_model:app


@app.get("/version")
def version() -> str:
    return "2026-12"
```

**Inside an application you already have**, mount it. Pass the lifespan on, because it is what
loads the model; without it requests get 503:

```python
iris = ab.create_app(Iris)
site = FastAPI(lifespan=iris.router.lifespan_context)
site.mount("/iris", iris)  # POST /iris/v1/classify
```

With `create_app`, logging is up to your application. Keep one worker process per GPU: each worker
loads its own copy of the model.

**Without a server**, call the engine:

```python
async with ab.Engine(Ocr(), max_pending=256, timeout_seconds=30) as engine:
    result = await engine.infer(image, {"min_score": 0.5})
    result.output  # what run() returned
    result.stages["recognize"].largest_batch  # did batching work?
```

Complete versions that run without weights are in
[examples](https://github.com/vasilypht/anybatch/tree/main/examples).

## Serving

```bash
anybatch serve my_model.py:Ocr --port 8000 \
  --max-batch-size recognize=128 --max-wait-ms 5 \
  --weights best.pt --langs ru,en
```

Options the server does not know go to the `__init__` of your model, converted by its type
annotations. `anybatch serve --help` lists the server's own.

### Configuration

Every setting can be changed without touching the code or the image. The stronger place wins:

```
arguments of ab.serve  <  YAML file  <  ANYBATCH_* variables  <  command line
```

```bash
ANYBATCH_PORT=9000 ANYBATCH_MODEL_WEIGHTS=/models/best.pt python my_model.py
```

```yaml
# anybatch serve --config config.yaml, or ANYBATCH_CONFIG=config.yaml
model: my_model.py:Ocr
max_pending: 512
stages:
  recognize: {max_batch_size: 64, max_wait_ms: 5}
options: # of the model
  weights: /models/best.pt
```

Give your model settings of its own with a pydantic class. They are checked before it loads:

```python
class OcrConfig(ab.Config):
    weights: Path
    min_score: float = Field(default=0.3, ge=0, le=1)  # ANYBATCH_MODEL_MIN_SCORE, --min-score


class Ocr(ab.Model):
    def __init__(self, config: OcrConfig) -> None: ...
```

Names and rules are in
[Running in production](https://github.com/vasilypht/anybatch/blob/main/docs/production.md#configuration).

### Endpoints

| Endpoint | |
|---|---|
| `POST /v1/<task>` | Inference: JSON with `input`, or files as `multipart/form-data` in the field `file` |
| `GET /v1/jobs/<id>` | A [background job](#background-jobs); `POST /v1/jobs/<id>/cancel` stops it |
| `GET /v1/models` | The served model |
| `GET /health` | 200 while requests are accepted |
| `GET /metrics` | Prometheus: requests, durations, queue time and batch size of every stage |
| `GET /docs` | Interactive documentation |
| `GET /playground` | A page for trying the model by hand |

```bash
curl localhost:8000/v1/ocr -F file=@page1.jpg -F file=@page2.jpg -F min_score=0.5
```

`usage` counts what was processed, `inputs` being images, texts, or rows; the total is in
`anybatch:inputs_total`. Models that work with tokens add `prompt_tokens` and `total_tokens`, summed in
`anybatch:prompt_tokens_total`. `timings` shows where the time went.

Errors look like OpenAI's: `{"error": {"message": …, "type": …, "code": 429}}`. A full queue
answers 429, a slow request 504, a wrong one 400. When a client disconnects, its queued work is
dropped.

Logs go to stdout as JSON. Failed and slow requests are always logged, successful ones are
sampled (`--access-log-sample`, 1% by default). Messages of model exceptions may quote a
client's input, so they appear only with `--log-level debug`.

### Background jobs

For work nobody waits for, such as an archive of scans, give the server a directory and send
`background=true`:

```bash
anybatch serve easyocr --langs ru,en --jobs-dir ./jobs

curl localhost:8000/v1/ocr -F file=@page1.jpg -F file=@page2.jpg -F background=true    # 202
curl localhost:8000/v1/jobs/ocr-5f0c…
curl -X POST localhost:8000/v1/jobs/ocr-5f0c…/cancel
```

```json
{
  "id": "ocr-5f0c…", "object": "job", "created": 1798233342, "finished": null, "model": "easyocr",
  "status": "in_progress", "progress": {"total": 200, "completed": 120, "failed": 1}
}
```

The status is `queued`, `in_progress`, `completed`, `failed` (every input failed), or `cancelled`.
A finished job also has `data` and `usage`, as in an ordinary response.

- **Other requests go first.** A job gets the places they leave free in a batch, and all of the model
  while there are none. Under constant full load it waits. An ordinary request may still have to wait
  for the batch that is running, and shares its own with the job. Two options hold jobs back:
  - `--jobs-concurrency 4` computes at most 4 of their inputs at a time, so batches stay short and
    other requests wait less. By default it is two full batches.
  - `--jobs-rpm 300` starts at most 300 inputs per minute over all jobs, evenly, and leaves the
    hardware idle in between. Use it when something else runs on the same GPU.
- **A bad input fails alone:** its entry in `data` has an `error` instead of a result.
- **A restart** continues unfinished jobs and does not repeat finished inputs. An input during which
  the server died three times is given up.
- **Several servers** need a directory each, and only the one that accepted a job knows it. To share
  jobs, [keep them in Redis](https://github.com/vasilypht/anybatch/blob/main/docs/background-jobs.md#several-servers)
  with `--jobs-redis-url`.
- **Client data** is in a SQLite file, which only the user of the server can read. An input is
  deleted once it is computed, a finished job after `--jobs-ttl-hours` (24).
- **Limits.** One request is still limited by `--max-body-mb` (64); split a larger archive into
  several jobs. With `--jobs-max-mb` (10240) of unfinished inputs, new jobs get a 429.

With [separate API keys](#api-keys), clients see only their own jobs.

### Playground

Open `http://localhost:8000/playground` to try the model without writing code: choose or paste an
image, move the thresholds, and see boxes, masks, text, or classes at once, next to the JSON and
the `curl` command that gives it. The form comes from the types of your model, so models of your own
have a page too: items with a `box` or a `polygon` are drawn on the image.

Two settings can be compared side by side, and the page writes the request as `curl` and as Python.
`--playground-examples samples/` offers files of a directory as inputs, for visitors without one.

The page loads nothing from other hosts and sends requests through the same API, with the same
keys. `--no-playground` turns it off, and `--no-docs` turns off `/docs`, `/redoc`, and
`/openapi.json` with it.

### API keys

Without a key the API is open. `--api-key` (or `ANYBATCH_API_KEY`) sets one key for everybody. To
give each client its own, list them in a file:

```bash
echo "mobile-app: $(openssl rand -hex 32)" >> clients.keys
echo "billing: $(openssl rand -hex 32)" >> clients.keys
chmod 600 clients.keys

anybatch serve yolo11n.pt --api-keys-file clients.keys    # or ANYBATCH_API_KEYS_FILE
curl localhost:8000/v1/detect -H "Authorization: Bearer <key>" -F file=@photo.jpg
```

- **Revoke a key** by deleting its line. This applies from the next request on, without a restart.
  That request also logs `api_keys_reloaded` with the clients that are left.
- **Replace a key** by adding a second line with the same name, and delete the old line once the
  client has switched.
- **A mistake in the file** does not lock clients out: the previous keys stay valid, and the log
  has `api_keys_not_reloaded` with the number of the line.

Logged requests have the name of the client in `client`, never the key.

> [!WARNING]
> Keys protect only `/v1`: `/health`, `/metrics`, `/docs`, and `/playground` stay open. The server listens on
> `127.0.0.1` by default and speaks plain HTTP, so put a proxy with TLS in front of it before
> opening it to a network. A model file is code: serve only files you trust.

## Python client

`anybatch-client` is a small separate package: applications that call a server do not install it.

```bash
pip install anybatch-client
```

```python
from anybatch_client import Client

with Client("http://localhost:8000") as client:
    result = client.detect("photo.jpg", conf=0.4)
    result.detections[0].label
```

There is a method for each task, `infer` for your own ones, and `AsyncClient` with the same
methods. See
[its README](https://github.com/vasilypht/anybatch/blob/main/client/README.md).

## How it works

```mermaid
flowchart LR
    a["request A<br/>run()"] --> dq
    b["request B<br/>run()"] --> dq
    subgraph engine ["Engine"]
        direction LR
        dq["queue<br/>detect"] --> slot{{"model thread<br/>one batch at a time"}}
        rq["queue<br/>recognize"] --> slot
        pool["CPU pool<br/>offload()"]
    end
    a -. "crops of A" .-> rq
    b -. "crops of B" .-> rq
```

Every request runs its own `run()` coroutine on the event loop. Batched methods run in a single
model thread, the one that loaded the weights, so they need no locks. When that thread is free,
the engine picks the stage whose turn it is, takes up to `max_batch_size` items with the same
key, one request after another, and hands them over.

## Roadmap

| | |
|---|---|
| ✅ | Batching engine and the model API |
| ✅ | HTTP server and `anybatch serve`: OpenAI-style API, Prometheus metrics, JSON logs |
| ✅ | Presets: YOLO, EasyOCR, PaddleOCR, image classifiers from timm, text embeddings, BERT for classification and NER, scikit-learn and boosting |
| ✅ | ONNX: YOLO and any model that takes tensors |
| ✅ | `anybatch bench` and a comparison with calling the libraries directly |
| ✅ | `anybatch tune`: the fastest options for a model, found by measuring |
| ✅ | Tracing with OpenTelemetry: decoding, queue, and stages of each request |
| ✅ | API keys: one for everybody, or one per client that can be revoked without a restart |
| ✅ | Background jobs that survive a restart, stored in SQLite; `submit` in the Python client |
| ✅ | Background jobs in Redis, shared by several servers |
| ✅ | Python client library: typed results and async calls instead of raw HTTP |
| ✅ | Playground: try the served model by hand in the browser |
| ✅ | An engine in a process of its own, with one or several API servers: `--engine process`, `--api-server-count` |
| ⏳ | Several GPUs |
| ⏳ | Docker images for CPU and GPU |

## Project layout

```
src/anybatch/
  model.py      what model authors use: Model, Params, @batched
  batcher.py    queues, grouping, fairness, splitting of failed batches
  engine.py     threads, admission, timeouts, shutdown
  inputs.py     decoding and checking of inputs, ab.Image
  presets/      YOLO, EasyOCR, PaddleOCR, timm, scikit-learn, ONNX
  serving.py    ab.serve and ab.create_app
  config.py     settings from code, YAML, variables, and the command line
  loading.py    model class and options from the command line
  bench.py      load generator
  tune.py       search for the fastest options
  cli.py        anybatch serve, bench, and tune
  server/       HTTP API, its processes, background jobs, API keys, logs, metrics, traces, the playground
  context.py    per-request timings
  errors.py     errors a caller can handle
client/         the anybatch-client package
examples/       models that run without weights
docs/           the documentation
benchmarks/     presets against calling the libraries directly
tests/          unit tests, and presets compared with the original libraries
tools/          the README banner
```

## Development

```bash
uv sync --all-extras
uv run ruff format && uv run ruff check && uv run pyright && uv run pytest
uv run pytest -m integration    # real weights, about 100 MB on the first run
```

Conventions, commands, and design decisions for people and coding agents are in
[AGENTS.md](https://github.com/vasilypht/anybatch/blob/main/AGENTS.md).

## License

[Apache-2.0](https://github.com/vasilypht/anybatch/blob/main/LICENSE). Models and their weights come with licenses of their own.
