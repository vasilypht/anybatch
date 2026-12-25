# Batching and tuning

## How a batch forms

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

Each request runs on the event loop. When it reaches a batched stage, its items join the queue of that
stage. One thread runs the batches of all stages, one at a time.

- **A batch is composed when the model becomes free, not before.** Items collect while the previous
  batch runs, so batches grow with the load by themselves.
- **`max_wait_ms` matters only while the model is idle.** The first item then waits this long for
  company, unless the batch fills up earlier.
- **Only items with the same key share a batch.** The presets for YOLO and EasyOCR group images by
  their shape after resizing, because one tensor holds images of one shape. The ONNX
  preset does the same for arrays. The other presets batch any inputs together.
- **Requests take turns inside a batch.** A document with 500 lines does not hold back a receipt with 5.
- **Overdue items go first,** before full batches with another key, so rare image sizes are not
  starved.
- **A failed batch is split in halves** until the item at fault is found. Its neighbors get their
  results. A batch that ran out of memory gets through in smaller parts the same way.

## Measure first

`anybatch bench` loads a running server. Each client sends its next request when the previous one is
answered:

```bash
anybatch bench photos/*.jpg --concurrency 1,8,32 --param conf=0.4
anybatch bench --input '[5.1, 3.5, 1.4, 0.2]' --seconds 5
```

| Option | Default | |
|---|---|---|
| `--url` | `http://127.0.0.1:8000` | Server to load |
| `--input` | none | JSON or text to send instead of files; repeatable |
| `--param` | none | Parameter of the model, `name=value`; repeatable |
| `--concurrency` | `1,8,32` | Numbers of clients to try, one after another |
| `--seconds` | 10 | Duration of each measurement |
| `--api-key` | `ANYBATCH_API_KEY` | Key of the server |
| `--output` | none | Also write the results to this JSON file |

It prints throughput and latency, and what explains them:

| Column | What it tells |
|---|---|
| mean batch | Whether requests are batched at all |
| model busy | Near 100%: the model is the bottleneck. Lower: it waits for the CPU or for clients |
| CPU cores | What decoding and postprocessing cost the server |

To see what batching itself gives, compare with the same server started with `--max-batch-size 1`.
Use inputs like those of your clients: images of one size batch better than real traffic.

## Tuning

| You see | Try |
|---|---|
| The model is busy and batches reach the limit | A larger `--max-batch-size`, while memory allows and throughput grows |
| The model is busy and batches stay small under load | Check the key: many different image sizes split the queue. Resize to a few sizes before batching |
| The model is idle, but the CPU cores are busy | Smaller images, or more cores. For JPEG files, make sure OpenCV is installed |
| About one core is busy and the model is light | [`--api-server-count 2`](production.md#several-api-servers), several copies, or more inputs per request |
| Single requests are slow without load | A smaller `--max-wait-ms`; 0 suits models that are faster than the wait |
| Many 429 | More capacity. A larger `--max-pending` helps with short peaks but adds latency, not throughput |
| Memory grows with large images | A smaller `--max-decoded`. A 12-megapixel photo takes 36 MB decoded |

Limits can be set for one stage. Its name is in the metrics and in the log event `model_loaded`:

```bash
anybatch serve easyocr --max-batch-size recognize=128 --max-batch-size detect=2 --max-wait-ms 2
```

| Preset | Stages and their largest batch | `max_wait_ms` |
|---|---|---|
| `yolo` | `forward` 16; 32 for classification | 5 |
| `easyocr` | `detect` 4, `recognize` 64 | 5 |
| `paddleocr` | `detect` 4, `orient` 64, `recognize` 32 | 5 |
| `timm` | `forward` 32 | 5 |
| `embeddings`, `transformers` | `forward` 32 texts of similar length | 5 |
| `sklearn` | `forward` 1024 | 0 |
| `onnx` | `forward` 32, or that of `yolo`; 1 if the file allows no more | 5; 0 if one at a time |

## What to expect

Batching pays off when the hardware runs a batch of 16 in much less time than 16 single inputs. That
is typical for GPUs and for vectorized CPU code such as scikit-learn. On 2 CPU cores it brings next to
nothing for YOLO and EasyOCR, because the cores are busy either way. PaddleOCR
gained nothing on 4 cores either.

Embeddings do gain on a CPU. With `multilingual-e5-small` on 4 cores and texts of 1 to 200 words, 32
clients got 135 requests per second, and 51 when the library was called for each request. A single
client got 44 instead of 55, because each text waits up to 5 ms for others to join its batch;
`--max-wait-ms 0` avoids that. A DistilBERT classifier behaved the same: 90 against 47
with 32 clients.

There are no results on a GPU yet. To compare a preset with calling its library for each request, run
this in a clone of the repository on a machine with a GPU:

```bash
uv run --all-extras python benchmarks/compare.py yolo
uv run --all-extras python benchmarks/compare.py easyocr
uv run --all-extras python benchmarks/compare.py paddleocr
uv run --all-extras python benchmarks/compare.py embeddings
uv run --all-extras python benchmarks/compare.py transformers
```
