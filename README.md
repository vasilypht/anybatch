<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vasilypht/anybatch/main/docs/images/banner-dark.png">
    <img src="https://raw.githubusercontent.com/vasilypht/anybatch/main/docs/images/banner.png" alt="anybatch: serve any model that is not an LLM, with batching built in; the lines of three requests are read in one batch" width="100%">
  </picture>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-1f4ed8" alt="Python 3.12+">
  <a href="https://github.com/vasilypht/anybatch/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-1f4ed8" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/typing-Pyright-1f4ed8" alt="Typed, checked with Pyright">
  <img src="https://img.shields.io/badge/status-early%20development-eb6834" alt="Status: early development">
</p>

<p align="center">
  <a href="#try-it-in-a-minute">Try it</a> ·
  <a href="#what-you-can-do-with-it">Examples</a> ·
  <a href="#serve-your-own-model">Your own model</a> ·
  <a href="#why-not-just-fastapi">Why not just FastAPI</a> ·
  <a href="#ready-made-models">Models</a> ·
  <a href="https://github.com/vasilypht/anybatch/blob/main/docs/README.md">Documentation</a> ·
  <a href="#roadmap">Roadmap</a>
</p>

**anybatch** turns a model into a service with one command: text recognition, object detection, BERT,
embeddings, scikit-learn, or a Python class of your own. When many clients come at once, it answers
them in batches, the way vLLM does for LLMs. You write no queue, no threads, and no HTTP code.

## Try it in a minute

Install it and start a model that reads text in images. It runs on a CPU, and its weights come with
the package:

```bash
pip install "anybatch[paddleocr]"
anybatch serve paddleocr
```

In another terminal, send it a [receipt](https://github.com/vasilypht/anybatch/blob/main/examples/receipt.png):

```bash
curl -O https://raw.githubusercontent.com/vasilypht/anybatch/main/examples/receipt.png
curl localhost:8000/v1/ocr -F file=@receipt.png
```

The answer, shortened here, has the whole text, and each line with its score and place in the image:

```json
{
  "id": "ocr-3f3e…", "object": "list", "created": 1798216385, "model": "paddleocr",
  "data": [{
    "index": 0, "object": "ocr",
    "text": "Corner Bakery\n25 December 2026, 09:41\nSourdough bread\n4.50\n…\nTOTAL\n14.20\n…",
    "lines": [
      {"text": "Corner Bakery", "score": 0.99995, "polygon": [[267, 52], [732, 57], [731, 130], [266, 125]]},
      …
    ]
  }],
  "usage": {"inputs": 1},
  "timings": {"decode_ms": 10.71, "queue_ms": 159.82, "infer_ms": 419.42, "total_ms": 470.08}
}
```

Or open <http://localhost:8000/playground> and drop the image there. Every model gets this page, your
own ones too:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/vasilypht/anybatch/main/docs/images/playground-dark.png">
    <img src="https://raw.githubusercontent.com/vasilypht/anybatch/main/docs/images/playground.png" alt="The playground: a receipt with a box around each line, the text that was read, and sliders for the parameters" width="100%">
  </picture>
</p>

To try a model without a server, stay in the terminal:

```bash
anybatch run paddleocr                              # a console: type a path, /help for the commands
anybatch run paddleocr receipt.png                  # one answer
anybatch run paddleocr scans/ -o results.jsonl      # a folder, one line of JSON per image
```

## What you can do with it

These examples use the [Python client](#python-client), `pip install anybatch-client`. Each server runs
one model.

**Count people in a photo.** `anybatch serve yolo11n.pt`

```python
from anybatch_client import Client

client = Client("http://localhost:8000")

photo = client.detect("street.jpg", conf=0.5)
print(sum(item.label == "person" for item in photo.detections))  # 4
```

**Search by meaning.** E5 expects `query: ` or `passage: ` before a text:

```bash
anybatch serve embeddings --weights intfloat/multilingual-e5-small \
  --prompts '{"query": "query: ", "passage": "passage: "}'
```

```python
notes = ["The bakery opens at 8", "Wi-Fi password: croissant", "Oven repair is on Tuesday"]

question = client.embeddings("how do I get online?", prompt_name="query").embedding
answers = client.embeddings_many(notes, prompt_name="passage")


def similarity(index: int) -> float:
    return sum(a * b for a, b in zip(question, answers[index].embedding))


print(notes[max(range(len(notes)), key=similarity)])  # Wi-Fi password: croissant
```

**Pick the best answers from what a search found.** `anybatch serve rerank --weights BAAI/bge-reranker-v2-m3`

```python
ranking = client.rerank("When will the oven be fixed?", notes, top_n=1)
print(notes[ranking.results[0].index])  # Oven repair is on Tuesday
```

**Find names and places in a text.** `anybatch serve transformers --weights dslim/bert-base-NER`

```python
for entity in client.ner("Anna lives in Berlin").entities:
    print(entity.label, entity.text)  # PER Anna, then LOC Berlin
```

**Read an archive of scans overnight.** `anybatch serve paddleocr --jobs-dir ./jobs`

```python
from pathlib import Path

job = client.submit("ocr", sorted(Path("scans").glob("*.png")))
texts = [page.text if page else "unreadable" for page in job.wait().results]
```

Such a [background job](https://github.com/vasilypht/anybatch/blob/main/docs/background-jobs.md) lets
other requests go first and survives a restart of the server.

## Serve your own model

Say you trained a scikit-learn model that tells which customers are about to leave. Describe one
customer, load the model, and predict for a list:

```python
# churn.py
import anybatch as ab
import joblib
import pandas as pd
from pydantic import BaseModel


class Customer(BaseModel):
    plan: str
    months: int
    support_calls: int


class Churn(ab.Model):
    task = "churn"

    def load(self) -> None:
        self.model = joblib.load("churn.joblib")

    @ab.batched(max_batch_size=256, max_wait_ms=0)
    def forward(self, customers: list[Customer]) -> list[float]:
        table = pd.DataFrame([customer.model_dump() for customer in customers])
        return self.model.predict_proba(table)[:, 1].round(2).tolist()
```

```bash
anybatch serve churn.py
curl localhost:8000/v1/churn -H "Content-Type: application/json" \
  -d '{"input": {"plan": "basic", "months": 2, "support_calls": 5}}'
```

```json
{"data": [{"index": 0, "object": "churn", "output": 0.98}], "usage": {"inputs": 1}}
```

Clients send one customer each, and `forward` gets many: 200 requests sent at once were answered in 7
batches. A wrong field gets a clear 400, `months: Input should be a valid integer`, and never
reaches the model.

**Models of several steps** read like code for one request. This one finds the lines of a page and then
reads them, and the lines of all pages in flight share batches:

```python
class Ocr(ab.Model):
    task = "ocr"

    @ab.batched(max_batch_size=8)
    def detect(self, pages: list[ab.Image]) -> list[Boxes]: ...

    @ab.batched(max_batch_size=64)
    def recognize(self, lines: list[ab.Image]) -> list[str]: ...

    async def run(self, page: ab.Image) -> list[str]:
        boxes = await self.detect(page)
        lines = await self.offload(cut_out, page, boxes)  # CPU work, in a thread pool
        return await self.recognize.map(lines)
```

PyTorch, ONNX Runtime, scikit-learn, or plain Python: anything that runs inside a method can be batched.
You can also start the server from Python, mount it in your FastAPI application, or use the engine
without HTTP. [Writing a model](https://github.com/vasilypht/anybatch/blob/main/docs/writing-models.md)
shows all of it, and [examples](https://github.com/vasilypht/anybatch/tree/main/examples) run without
weights.

## Why not just FastAPI

A handler that calls the model works for one client. This is what you would add for many, and what
anybatch already has:

| | |
|---|---|
| **Batches across requests** | A batch is put together when the model becomes free, so batches grow with the load by themselves |
| **Fairness** | Requests take turns inside a batch: a document of 500 lines does not hold back a receipt of 5 |
| **One bad input fails alone** | A failed batch is split until the culprit is found; its neighbors get their results |
| **Overload** | A full queue answers 429 at once, slow requests time out, and work of clients that left is dropped |
| **Background jobs** | Send a pile of files, get an id, collect the results later |
| **API keys** | One per client, revoked without a restart |
| **Monitoring** | Prometheus metrics for every step, logs without client data, readable or in JSON, OpenTelemetry traces |
| **Tuning** | `anybatch tune` tries options on your machine and prints the fastest command |

The API follows the style of OpenAI's: `model` and `input` in, `data` out. OpenAI's own client works with
the embeddings.

## Ready-made models

| Extra | Start | You get |
|---|---|---|
| `yolo` | `anybatch serve yolo11n.pt`, or your `best.pt` | Objects, masks, or classes, by the weights |
| `paddleocr` | `anybatch serve paddleocr --lang ru` | Text in images |
| `easyocr` | `anybatch serve easyocr --langs ru,en` | Text in images |
| `timm` | `anybatch serve timm --weights resnet50.a1_in1k` | Classes of images |
| `embeddings` | `anybatch serve embeddings --weights intfloat/multilingual-e5-small` | Vectors of texts |
| `rerank` | `anybatch serve rerank --weights BAAI/bge-reranker-v2-m3` | Documents ordered by relevance to a query |
| `transformers` | `anybatch serve transformers --weights dslim/bert-base-NER` | Classes of texts, or names in them, by the weights |
| `sklearn` | `anybatch serve model.joblib` | Predictions for rows of a table; XGBoost, LightGBM, and CatBoost too |
| `onnx` | `anybatch serve model.onnx` | Whatever the model returns; an exported YOLO answers like its `.pt` file |

For a file or a folder of your own, `anybatch serve best.pt` or `anybatch serve ./my-bert`,
[the contents choose the preset](https://github.com/vasilypht/anybatch/blob/main/docs/presets.md#which-preset-serves-a-file).

Install the extra of the model you need, such as `pip install "anybatch[yolo]"`. Missing weights are
downloaded on the first start. [Tests](https://github.com/vasilypht/anybatch/tree/main/tests/integration)
compare the results with the original libraries, with several requests in a batch. Options, parameters,
and responses are in [Presets](https://github.com/vasilypht/anybatch/blob/main/docs/presets.md).

> [!IMPORTANT]
> The `yolo` extra installs [ultralytics](https://github.com/ultralytics/ultralytics), which is
> licensed under AGPL-3.0. Whoever serves YOLO models has to comply with that license or buy a
> commercial one.

## Python client

`anybatch-client` is a small separate package with typed results, so your application does not install
the server:

```python
from anybatch_client import AsyncClient

async with AsyncClient("http://localhost:8000") as client:
    results = await asyncio.gather(*(client.ocr(path) for path in paths))  # these share batches
```

There is a method for each task and `infer` for your own. See
[its README](https://github.com/vasilypht/anybatch/blob/main/client/README.md).

## How fast is it

Batching pays off when the hardware runs 16 inputs together in much less time than one by one.

| 32 clients, RTX 5060 Ti | Library called for each request | anybatch |
|---|---:|---:|
| Embeddings, `multilingual-e5-small` | 289 requests/s | **1308 requests/s** |
| Text classifier, DistilBERT | 484 requests/s | **1421 requests/s** |
| Detection, `yolo11n.pt` | 176 requests/s | **683 requests/s** |

| 32 clients, 4 CPU cores | Library called for each request | anybatch |
|---|---:|---:|
| Embeddings, `multilingual-e5-small` | 51 requests/s | **135 requests/s** |
| Text classifier, DistilBERT | 47 requests/s | **90 requests/s** |

YOLO, EasyOCR, and PaddleOCR gained next to nothing on a CPU, because one input already keeps all cores
busy. A single client gains nothing either.
[Batching and tuning](https://github.com/vasilypht/anybatch/blob/main/docs/batching.md) has the details
and shows how to measure your own model with `anybatch bench`.

## Before you open it to others

> [!WARNING]
> Without [API keys](https://github.com/vasilypht/anybatch/blob/main/docs/production.md#api-keys) the API
> is open, and keys protect only `/v1`. The server listens on `127.0.0.1` by default and speaks plain
> HTTP, so put a proxy with TLS in front of it. A model file is code: serve only files you trust.

[Running in production](https://github.com/vasilypht/anybatch/blob/main/docs/production.md) covers
| [Docker](https://github.com/vasilypht/anybatch/blob/main/docs/docker.md) | build an image for the CPU or a GPU |
settings from YAML and variables, keys, logs, metrics, tracing, and several API servers for light models.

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

## Roadmap

| | |
|---|---|
| ✅ | Batching engine and the model API |
| ✅ | HTTP server and `anybatch serve`: OpenAI-style API, Prometheus metrics, logs for people or in JSON |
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
| ✅ | `anybatch run`: a console for trying a model without a server, and results in JSONL |
| ✅ | An engine in a process of its own, with one or several API servers: `--engine process`, `--api-server-count` |
| ✅ | A Dockerfile for CPU and GPU images |
| ⏳ | Several GPUs |

## Development

```bash
git clone https://github.com/vasilypht/anybatch && cd anybatch
uv sync --all-extras
uv run ruff format && uv run ruff check && uv run pyright && uv run pytest
```

The layout of the code, conventions, and design decisions, for people and coding agents, are in
[AGENTS.md](https://github.com/vasilypht/anybatch/blob/main/AGENTS.md).

## License

[Apache-2.0](https://github.com/vasilypht/anybatch/blob/main/LICENSE). Models and their weights come with licenses of their own.
