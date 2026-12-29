---
template: home.html
title: Serve OCR, YOLO, BERT, and embeddings with batching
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
| `anybatch serve speech` | [Text of recordings](presets.md#speech), with timestamps |
| `anybatch serve model.joblib` | [Predictions for rows of a table](presets.md#scikit-learn) |
| `anybatch serve model.onnx` | [Whatever the model returns](presets.md#onnx) |

![The playground: a receipt with a box around each line, the text that was read, and sliders for the parameters](images/playground.png#only-light)
![The playground: a receipt with a box around each line, the text that was read, and sliders for the parameters](images/playground-dark.png#only-dark)

</section>

<section class="ab-band" markdown>

## What you send, what you get

<div class="tabs" markdown>

<div class="ab-pair" data-title="Read text" markdown>

```bash title="anybatch serve paddleocr"
curl localhost:8000/v1/ocr \
  -F file=@receipt.png
```

```json title="Response, shortened"
{"text": "Corner Bakery\n25 December 2026, 09:41\n…",
 "lines": [
   {"text": "Corner Bakery", "score": 0.99995,
    "polygon": [[267, 52], [732, 57],
                [731, 130], [266, 125]]}
 ]}
```

</div>

<div class="ab-pair" data-title="Find objects" markdown>

```bash title="anybatch serve yolo11n.pt"
curl localhost:8000/v1/detect \
  -F file=@photo.jpg -F conf=0.8
```

```json title="Response, shortened"
{"width": 810, "height": 1080,
 "detections": [
   {"label": "bus", "score": 0.9402,
    "box": [3.83, 229.36, 796.19, 728.41]}
 ]}
```

</div>

<div class="ab-pair" data-title="Find names" markdown>

```bash title="anybatch serve transformers --weights dslim/bert-base-NER"
curl localhost:8000/v1/ner \
  -H "Content-Type: application/json" \
  -d '{"input": "Anna lives in Berlin"}'
```

```json title="Response, shortened"
{"entities": [
   {"label": "PER", "score": 0.9945, "text": "Anna"},
   {"label": "LOC", "score": 0.9992, "text": "Berlin"}
 ]}
```

</div>

<div class="ab-pair" data-title="Rank documents" markdown>

```bash title="anybatch serve rerank --weights BAAI/bge-reranker-v2-m3"
curl localhost:8000/v1/rerank \
  -H "Content-Type: application/json" -d '{
  "query": "What is the capital of France?",
  "documents": ["Berlin is the capital of Germany.",
                "Paris is the capital of France."],
  "top_n": 1}'
```

```json title="Response, shortened"
{"results": [
   {"index": 1, "relevance_score": 0.9998}
 ]}
```

</div>

</div>

More: [YOLO on photos and videos](serve-yolo.md), [PaddleOCR on PDF files](serve-paddleocr.md),
[search with embeddings and a reranker](semantic-search.md), [your own PyTorch model](serve-pytorch.md)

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

```python title="churn.py" hl_lines="19 20"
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

## Up to 8.8 times more requests on the same GPU

Requests per second from 32 clients on an RTX 5060 Ti, against calling the library for each request. The longer the
bar, the more times faster than the library.

<div class="ab-bars">
  <div><b>Embeddings, multilingual-e5-small</b><p style="--w:11.3%"><i></i>294 library</p><p class="ab-plain" style="--w:59.7%"><i></i>1545 anybatch</p><p class="ab-fast" style="--w:100.0%"><i></i>2588 with --half</p></div>
  <div><b>Text classifier, DistilBERT</b><p style="--w:11.3%"><i></i>476 library</p><p class="ab-plain" style="--w:35.3%"><i></i>1483 anybatch</p><p class="ab-fast" style="--w:74.6%"><i></i>3134 with --half</p></div>
  <div><b>Detection, yolo11n.pt</b><p style="--w:11.3%"><i></i>239 library</p><p class="ab-plain" style="--w:25.0%"><i></i>527 anybatch</p><p class="ab-fast" style="--w:64.4%"><i></i>1355 with --half --tensorrt</p></div>
  <div><b>Text in images, EasyOCR</b><p style="--w:11.3%"><i></i>8.4 library</p><p class="ab-plain" style="--w:23.6%"><i></i>17.5 anybatch</p><p class="ab-fast" style="--w:43.6%"><i></i>32.3 with --half</p></div>
</div>

`--half` computes with 16-bit floats, which [changes the answers slightly](batching.md#on-a-gpu); the library ran with
its defaults. A single client gains little without options, and YOLO, EasyOCR, and PaddleOCR gain next to nothing on a
CPU, where one input already keeps all cores busy. [How this was measured](batching.md#on-a-gpu), and how to find the
fastest options for your own model with [`anybatch tune`](batching.md#tuning).

</section>

<section class="ab-band" markdown>

## What you would otherwise add to FastAPI

<div class="grid cards ab-facts" markdown>

- :lucide-layers:

    **Batches across requests**

    A batch is put together when the model becomes free, so batches [grow with the load](batching.md) by themselves.

- :lucide-scale:

    **Fairness**

    Requests take turns inside a batch: a document of 500 lines does not hold back a receipt of 5.

- :lucide-shield-check:

    **One bad input fails alone**

    A failed batch is split until the culprit is found; its neighbors get their results.

- :lucide-gauge:

    **Overload**

    A full queue answers 429 at once, slow requests time out, and work of clients that left is dropped.

- :lucide-clock:

    **Background jobs**

    Send a pile of files, get an id, and [collect the results](background-jobs.md) later, even after a restart.

- :lucide-key-round:

    **API keys**

    [One per client](production.md#api-keys), revoked without a restart.

- :lucide-activity:

    **Monitoring**

    Prometheus metrics for every step, logs without client data, and [OpenTelemetry traces](production.md#tracing).

- :lucide-sliders-horizontal:

    **Tuning**

    `anybatch tune` tries options on your machine and prints the [fastest command](batching.md#tuning).

</div>

</section>
