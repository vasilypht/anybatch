<p align="center">
  <img src="docs/images/banner.png" alt="anybatch: async dynamic batching for models that are not LLMs; the lines of three OCR requests are recognized in one batch" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12%2B-1f4ed8" alt="Python 3.12+">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-1f4ed8" alt="Apache-2.0 license"></a>
  <img src="https://img.shields.io/badge/typing-Pyright-1f4ed8" alt="Typed, checked with Pyright">
  <img src="https://img.shields.io/badge/status-early%20development-eb6834" alt="Status: early development">
</p>

<p align="center">
  <a href="#features">Features</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#writing-a-model">Writing a model</a> ·
  <a href="#how-it-works">How it works</a> ·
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
> The batching engine and the model API work today, from Python. The HTTP server, the
> `anybatch serve` command, and the ready-made presets are next: see the [roadmap](#roadmap).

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
- **Any runtime.** The core does not import PyTorch. Whatever runs inside a Python method can be
  batched: PyTorch, ONNX Runtime, scikit-learn.

## Quick start

```bash
git clone https://github.com/vasilypht/anybatch && cd anybatch
uv sync
uv run python examples/two_stages.py    # a toy OCR model, no weights needed
```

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


class Iris(ab.Model[list[float]]):
    task = "classify"

    def load(self) -> None:
        self.model = joblib.load("iris.joblib")

    @ab.batched(max_batch_size=256, max_wait_ms=0)
    def forward(self, rows: list[list[float]]) -> list[int]:
        return self.model.predict(np.asarray(rows)).tolist()
```

**Several stages, with parameters.** `run` handles one request and reads top to bottom;
`await self.detect(image)` joins a batch with other requests, `self.recognize.map(crops)` sends
several items at once, and `self.offload` keeps CPU work off the event loop:

```python
class OcrParams(ab.Params):
    min_score: float = 0.3


class Ocr(ab.Model[Image, OcrParams]):
    task = "ocr"

    @ab.batched(max_batch_size=8, key=image_shape)  # only equal shapes share a batch
    def detect(self, images: list[Image]) -> list[Boxes]: ...

    @ab.batched(max_batch_size=64, key=width_bucket)
    def recognize(self, crops: list[Image]) -> list[Line]: ...

    async def run(self, item: Image, params: OcrParams) -> list[Line]:
        boxes = await self.detect(item)
        crops = await self.offload(cut_out, item, boxes)
        lines = await self.recognize.map(crops)
        return [line for line in lines if line.score >= params.min_score]
```

**Running it:**

```python
async with ab.Engine(Ocr(), max_pending=256, timeout_seconds=30) as engine:
    result = await engine.infer(image, {"min_score": 0.5})
    result.output  # what run() returned
    result.stages["recognize"].largest_batch  # did batching work?
```

Complete versions that run without weights are in [examples](examples).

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
| ⏳ | HTTP server and `anybatch serve`: OpenAI-style API (`model` and `input` in, `data` out), Prometheus metrics, JSON logs |
| ⏳ | Presets: YOLO detection and masks, EasyOCR |
| ⏳ | `anybatch bench`, then an engine in a subprocess and a comparison of the two |
| ⏳ | Image classifiers, scikit-learn and boosting, ONNX |
| ⏳ | More OCR models, BERT, several GPUs |

## Project layout

```
src/anybatch/
  model.py      what model authors use: Model, Params, @batched
  batcher.py    queues, grouping, fairness, splitting of failed batches
  engine.py     threads, admission, timeouts, shutdown
  context.py    per-request timings
  errors.py     errors a caller can handle
examples/       models that run without weights
tests/          unit tests; the batcher is tested on a virtual clock
tools/          the README banner
```

## Development

```bash
uv sync
uv run ruff format && uv run ruff check && uv run pyright && uv run pytest
```

Conventions, commands, and design decisions for people and coding agents are in
[AGENTS.md](AGENTS.md).

## License

[Apache-2.0](LICENSE). Models and their weights come with licenses of their own.
