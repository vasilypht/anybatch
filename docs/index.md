---
template: home.html
description: Serve OCR, YOLO, BERT, embeddings, and classic ML with one command and batching built in
---

<!-- The home page of the site; its top is in website/home.html. On GitHub, start from README.md. -->

<section class="ab-band" markdown>

## One command per model

The answer to `anybatch serve` is an HTTP API in the style of OpenAI's, and a page at `/playground` for
trying the model by hand. [All options and responses](presets.md)

| Start | You get |
|---|---|
| `anybatch serve yolo11n.pt` | [Objects, masks, or classes](presets.md#yolo), by the weights |
| `anybatch serve paddleocr` | [Text in images](presets.md#paddleocr); [EasyOCR](presets.md#easyocr) too |
| `anybatch serve timm --weights resnet50.a1_in1k` | [Classes of images](presets.md#timm) |
| `anybatch serve embeddings --weights intfloat/multilingual-e5-small` | [Vectors of texts](presets.md#embeddings) |
| `anybatch serve rerank --weights BAAI/bge-reranker-v2-m3` | [Documents ordered by relevance](presets.md#rerank) to a query |
| `anybatch serve transformers --weights dslim/bert-base-NER` | [Classes of texts, or names in them](presets.md#transformers) |
| `anybatch serve model.joblib` | [Predictions for rows of a table](presets.md#scikit-learn) |
| `anybatch serve model.onnx` | [Whatever the model returns](presets.md#onnx) |

![The playground: a receipt with a box around each line, the text that was read, and sliders for the parameters](images/playground.png#only-light)
![The playground: a receipt with a box around each line, the text that was read, and sliders for the parameters](images/playground-dark.png#only-dark)

</section>

<section class="ab-band ab-split" markdown>

<div markdown>

## Your own model is a class

Clients send one input each, and `forward` gets many. There is no queue, no threads, and no HTTP code
to write.

Types in the signature check the input: a wrong field gets a clear 400 and never reaches the model.
PyTorch, ONNX Runtime, scikit-learn, or plain Python, anything that runs inside a method can be batched.

[Writing a model](writing-models.md){ .md-button }

</div>

```python title="churn.py"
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
        table = pd.DataFrame([c.model_dump() for c in customers])
        return self.model.predict_proba(table)[:, 1].tolist()
```

</section>

<section class="ab-band" markdown>

## Up to 4.5 times more requests on the same GPU

Requests per second from 32 clients on an RTX 5060 Ti, against calling the library for each request.

<div class="ab-bars">
  <div><b>Embeddings, multilingual-e5-small</b><p style="--w:20.3%"><i></i>289 library</p><p class="ab-fast" style="--w:92%"><i></i>1308 anybatch</p></div>
  <div><b>Text classifier, DistilBERT</b><p style="--w:34.1%"><i></i>484 library</p><p class="ab-fast" style="--w:100%"><i></i>1421 anybatch</p></div>
  <div><b>Detection, yolo11n.pt</b><p style="--w:12.4%"><i></i>176 library</p><p class="ab-fast" style="--w:48.1%"><i></i>683 anybatch</p></div>
</div>

A single client gains nothing, and neither do YOLO, EasyOCR, and PaddleOCR on a CPU, where one input
already keeps all cores busy. [How this was measured](batching.md#what-to-expect), and how to measure
your own model with `anybatch bench`.

</section>

<section class="ab-band" markdown>

## What you would otherwise add to FastAPI

<div class="ab-facts" markdown>

**Batches across requests.** A batch is put together when the model becomes free, so batches
[grow with the load](batching.md) by themselves.

**Fairness.** Requests take turns inside a batch: a document of 500 lines does not hold back a receipt
of 5.

**One bad input fails alone.** A failed batch is split until the culprit is found; its neighbors get
their results.

**Overload.** A full queue answers 429 at once, slow requests time out, and work of clients that left
is dropped.

**Background jobs.** Send a pile of files, get an id, and [collect the results](background-jobs.md)
later, even after a restart.

**API keys.** [One per client](production.md#api-keys), revoked without a restart.

**Monitoring.** Prometheus metrics for every step, logs without client data, and
[OpenTelemetry traces](production.md#tracing).

**Tuning.** `anybatch tune` tries options on your machine and prints the
[fastest command](batching.md#tuning).

</div>

</section>
