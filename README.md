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
  <a href="https://pypistats.org/packages/anybatch"><img src="https://img.shields.io/pypi/dm/anybatch?label=PyPI%20downloads&color=1f4ed8" alt="Downloads from PyPI per month"></a>
  <a href="https://hub.docker.com/r/vasilypht/anybatch"><img src="https://img.shields.io/docker/pulls/vasilypht/anybatch?label=Docker%20pulls&color=1f4ed8" alt="Pulls from Docker Hub"></a>
</p>

<p align="center">
  <a href="https://vasilypht.github.io/anybatch/"><b>Documentation</b></a> ·
  <a href="https://vasilypht.github.io/anybatch/getting-started/">Getting started</a> ·
  <a href="https://vasilypht.github.io/anybatch/examples/">Examples</a> ·
  <a href="https://vasilypht.github.io/anybatch/writing-models/">Your own model</a> ·
  <a href="https://vasilypht.github.io/anybatch/roadmap/">Roadmap</a>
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

Or without installing it, in [Docker](https://vasilypht.github.io/anybatch/docker/):

```bash
docker run -p 127.0.0.1:8000:8000 vasilypht/anybatch paddleocr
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

Or open <http://localhost:8000/playground> and drop the image there. Every model gets this page.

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
| `speech` | `anybatch serve speech` | Text of recordings in Russian and English, with the time of every phrase and word |
| `sklearn` | `anybatch serve model.joblib` | Predictions for rows of a table; XGBoost, LightGBM, and CatBoost too |
| `onnx` | `anybatch serve model.onnx` | Whatever the model returns; an exported YOLO answers like its `.pt` file |

Install the extra of the model you need. [Presets](https://vasilypht.github.io/anybatch/presets/) has the options, parameters, and
responses. Step by step: [YOLO on photos and videos](https://vasilypht.github.io/anybatch/serve-yolo/),
[PaddleOCR on PDF files](https://vasilypht.github.io/anybatch/serve-paddleocr/), and
[search with embeddings and a reranker](https://vasilypht.github.io/anybatch/semantic-search/). A model of your own is [a Python class](https://vasilypht.github.io/anybatch/writing-models/) with a method that takes a list.

> [!IMPORTANT]
> The `yolo` extra installs [ultralytics](https://github.com/ultralytics/ultralytics), which is
> licensed under AGPL-3.0. Whoever serves YOLO models has to comply with that license or buy a
> commercial one.

## Learn more

With 32 clients on one GPU, a model for embeddings answered 5.3 times more requests than when the library
was called for each of them, and 8.8 times more with 16-bit floats; a single client gains little. [Batching and tuning](https://vasilypht.github.io/anybatch/batching/) has the
measurements. [The documentation](https://vasilypht.github.io/anybatch/) also covers the
[HTTP API](https://vasilypht.github.io/anybatch/http-api/), the [Python client](https://vasilypht.github.io/anybatch/python-client/),
[background jobs](https://vasilypht.github.io/anybatch/background-jobs/), and [Docker](https://vasilypht.github.io/anybatch/docker/).

A ready-made [dashboard for Grafana](https://vasilypht.github.io/anybatch/production/#dashboard-for-grafana) shows the
load, the batches, and the response time of your servers:

<p align="center">
  <img src="https://raw.githubusercontent.com/vasilypht/anybatch/main/docs/images/grafana.png" alt="The Grafana dashboard of anybatch: requests per second, response time, batch size, and load" width="100%">
</p>

> [!WARNING]
> Without [API keys](https://vasilypht.github.io/anybatch/production/#api-keys) the API is open. Read
> [Running in production](https://vasilypht.github.io/anybatch/production/) before you let others in. A model file is
> code: serve only files you trust.

## Development

```bash
git clone https://github.com/vasilypht/anybatch && cd anybatch
uv sync --all-extras --no-extra tensorrt
uv run ruff format && uv run ruff check && uv run pyright && uv run pytest
```

The layout of the code, conventions, and design decisions, for people and coding agents, are in
[AGENTS.md](https://github.com/vasilypht/anybatch/blob/main/AGENTS.md).

## License

[Apache-2.0](https://github.com/vasilypht/anybatch/blob/main/LICENSE). Models and their weights come with licenses of their own.
