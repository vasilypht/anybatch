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
- **On a GPU the next batch starts while the current one is computed.** One thread prepares it and
  queues it on the GPU, another waits for the results. It starts early only if it is full or at least as
  large as the running batch; otherwise it goes on collecting items until the GPU is free. See
  [Preparing batches ahead](#preparing-batches-ahead).
- **`max_wait_ms` matters only while the model is idle.** The first item then waits this long for
  company, unless the batch fills up earlier.
- **Only items with the same key share a batch.** The presets for YOLO and EasyOCR group images by
  their shape after resizing, because one tensor holds images of one shape. The ONNX
  preset does the same for arrays. Texts are grouped by length, unless they are batched
  [without padding](#batches-without-padding). The other presets batch any inputs together.
- **Requests take turns inside a batch.** A document with 500 lines does not hold back a receipt with 5.
- **Overdue items go first,** before full batches with another key, so rare image sizes are not
  starved.
- **A failed batch is split in halves** until the item at fault is found. Its neighbors get their
  results. A batch that ran out of memory gets through in smaller parts the same way.

### Preparing batches ahead

`--no-prepare-ahead` turns it off, `--prepare-ahead` turns it on where it is off by default. The server
shows which one it is when it starts, on the line `prepare ahead` and in the log event `model_loaded`.

| Preset, in PyTorch on an NVIDIA GPU | Default | Why |
|---|---|---|
| `yolo`, `timm` | on | `yolo11n.pt` with `--half` and 64 clients answered 14% to 20% more requests on an RTX 5060 Ti, and no fewer with one client. For `resnet18` and `resnet50` it changed nothing, -1% to +1% |
| `embeddings`, `rerank`, `transformers` | off | From 6% fewer to 6% more. A MiniLM reranker gained 3% to 6% with 64 clients, so try it under a heavy load |

Everything else runs one batch after another, whatever the option: OCR, ONNX, your own models, and any
model on the CPU. The option changes when a batch starts, not how it is computed.

### Compiled networks

`--compile` is for small text models on an NVIDIA GPU, in the presets `embeddings`, `rerank`, and `transformers`.
Such models spend most of a batch starting operations from Python. The option compiles the network with
`torch.compile` and records its operations into CUDA graphs, which start all of them at once.

Requests per second without the option and with it, on an RTX 5060 Ti with `--half`, for sentences of 4 to 63
words and, for the reranker, 10 of them in a request:

| Model | 1 client | 8 clients | 64 clients |
|---|---:|---:|---:|
| `multilingual-e5-small` | 367 → 769 (2.1x) | 1046 → 2138 (2.0x) | 3141 → 4497 (1.4x) |
| `ms-marco-MiniLM-L6-v2` | 171 → 337 (2.0x) | 720 → 930 (1.3x) | 887 → 1097 (1.2x) |
| DistilBERT classifier | 571 → 502 (0.9x) | 1596 → 1930 (1.2x) | 3338 → 4038 (1.2x) |

DistilBERT lost 12% with one client, so compare both ways with [`anybatch bench`](#measure-first). The labels were
the same; scores differed by up to 0.008 and the numbers of a vector by up to 0.0003. The larger the batch and the
longer the texts, the smaller the gain: 32 texts of 256 tokens took 4% to 12% less time. Large models have not
been measured, but they keep the GPU busy anyway.

- **The start takes longer**, 9 to 16 seconds instead of 3 to 5 for these models, and 7 to 10 the next time: the
  network is compiled once, and then a graph is recorded for each of up to 40 shapes. PyTorch keeps the compiled
  code in a temporary folder; set `TORCHINDUCTOR_CACHE_DIR` to a folder that outlives the container to keep it.
- **Batches are padded to a few shapes**: 2, 4, 8, 16, or 32 texts of 16, 32, 64, 128, 160, 192, 224, or 256
  tokens. Larger batches and longer texts run as without the option. With `--half` on an NVIDIA GPU so do all
  batches over 1024 tokens, because they are faster [without padding](#batches-without-padding).
- **Some requests are not compiled**: those with a prompt, for embedding models that leave the prompt out of the
  average.
- **It needs recent libraries**, tested with PyTorch from 2.9 on, transformers 5.27, and sentence-transformers 6.3.
  With older ones the server may refuse to start and say that the model cannot be compiled.
- On a CPU the option works too, but needs a C++ compiler.

### Batches without padding

A usual batch of texts is a rectangle: short texts are padded to the longest one, so only texts of similar length
share a batch. On an NVIDIA GPU with `--half`, `embeddings`, `rerank`, and `transformers` put all texts into one row
instead, and each text pays attention only to itself. Texts of any length then share a batch of up to 4096 tokens and
128 texts. It is on by default, and `--no-packing` turns it off.

Requests per second with `--no-packing` and without it, on an RTX 5060 Ti with `--half`, for a mix of short and long
texts, most of them short; for the rerankers, up to 10 of them in a request:

| Model | 1 client | 8 clients | 64 clients, 32 for large models |
|---|---:|---:|---:|
| `ms-marco-MiniLM-L6-v2` | 127 → 381 (3.0x) | 458 → 911 (2.0x) | 675 → 908 (1.3x) |
| `bge-reranker-v2-m3` | 34 → 63 (1.8x) | 57 → 71 (1.2x) | 58 → 68 (1.2x) |
| `Qwen3-Reranker-0.6B` | 14 → 21 (1.5x) | 17 → 19 (1.2x) | 16 → 19 (1.2x) |
| `Qwen3-Embedding-0.6B` | 86 → 86 (1.0x) | 212 → 252 (1.2x) | 318 → 400 (1.3x) |
| DistilBERT classifier | 553 → 554 (1.0x) | 1260 → 1451 (1.2x) | 1937 → 2499 (1.3x) |
| `bert-base-NER` | 295 → 298 (1.0x) | 762 → 818 (1.1x) | 1123 → 1437 (1.3x) |
| `multilingual-e5-small` | 358 → 361 (1.0x) | 1140 → 941 (0.8x) | 2035 → 2681 (1.3x) |

`multilingual-e5-small` lost 17% with 8 clients, although its network took no longer for the same batches. Up to
about 32 clients it is fastest with `--compile --no-packing`: about 1.6 times as fast with 8 clients and 1.2 times
with 32. Compare the options for your own small model with [`anybatch bench`](#measure-first).

A single text is computed the usual way: it has no padding, and small models were 16% to 19% slower with a row of one
text. Labels were the same as in padded batches; scores differed by up to 0.05 for `Qwen3-Reranker-0.6B` and 0.008
for the others, and the numbers of a vector by up to 0.0008.

- **Nothing to install**: the attention for it, Flash Attention, is a part of recent versions of PyTorch; it was
  measured with 2.16. With older ones batches are padded.
- **Architectures**: BERT, RoBERTa, XLM-RoBERTa, DistilBERT, and Qwen3. For others the server logs
  `packing_unavailable` at the start and pads batches.
- **With `--compile`** batches of up to 1024 tokens, padding included, run compiled, and larger ones in a row.
- `--max-batch-size` still limits the number of texts, 128 by default here. The limit of tokens is fixed.

#### Common beginnings

Qwen3-Reranker gets the same instruction and the same query in front of every document. In batches without padding they
are computed once for all texts that begin with them, and so is any other common beginning, such as the instruction of
`Qwen3-Embedding`. It works only for models where a word sees just the words before it: of the architectures above,
that is Qwen3. There is no option of its own; `--no-packing` turns it off too.

Requests per second of `Qwen3-Reranker-0.6B` before this and with it, on an RTX 5060 Ti with `--half`, with 20 documents
in a request and queries of 8 words:

| Words in a document | 1 client | 8 clients | 32 clients |
|---|---:|---:|---:|
| 5 to 20 | 17 → 44 (2.5x) | 16 → 54 (3.3x) | 14 → 40 (2.8x) |
| 30 to 80 | 11 → 21 (1.9x) | 11 → 20 (1.9x) | 7.5 → 19 (2.6x) |
| 5 to 350, most of them short | 9.4 → 16 (1.7x) | 8.8 → 18 (2.0x) | 6.4 → 13 (2.0x) |

The scores were as close to those of sentence-transformers in 32-bit floats as before: within 0.04.
`Qwen3-Embedding-0.6B` was as fast as before on texts with nothing in common. Batches where less than 5% of the tokens
repeat are computed in full.

### CUDA graphs of YOLO

`yolo` has `--cuda-graphs` instead, for detection and segmentation on an NVIDIA GPU. It records the operations of
the network at the start and then launches them together, without `torch.compile`: one compilation for any shape was
slower for YOLO and took a minute.

Requests per second of `yolo11n.pt` with `--half` on an RTX 5060 Ti, photos of 810x1080 and 1280x720:

| Clients | As is | `--cuda-graphs` |
| --- | --- | --- |
| 1 | 168 | 258 |
| 8 | 552 | 1103 |
| 64 | 981 | 1244 |

The boxes were the same. The server started in 5 to 6 seconds instead of 2 to 3 and took about 1.2 GB more memory of
the GPU.

- **Usual photos only**: square, 4:3, 3:2, and 16:9, standing or lying, in batches of 1 to 16. Others run as without
  the option, because padding them to a usual shape would change the boxes.
- **For small networks.** The network of `yolo11n.pt` alone took 1.1 ms instead of 2.4 for one photo and as long as
  without the option for 16, but starting a batch took less of the time of Python. The network of `yolo11m.pt` gained nothing.
- It is off unless you ask for it. `--no-cuda-graphs` turns it off when a configuration file or a variable has turned
  it on. Without an NVIDIA GPU it only logs a warning.

### TensorRT for YOLO

With `--tensorrt`, NVIDIA's TensorRT runs the network of `yolo` instead of PyTorch, for detection and segmentation on
an NVIDIA GPU. It is for networks from `m` up, which keep the GPU busy, so that `--cuda-graphs` gains little:

```bash
pip install "anybatch[yolo,tensorrt]"
anybatch serve yolo11m.pt --half --tensorrt
```

Requests per second with `--half` on an RTX 5060 Ti, photos of 810x1080 and 1280x720:

| Model | Clients | As is | `--cuda-graphs` | `--tensorrt` |
| --- | --- | --- | --- | --- |
| `yolo11m.pt` | 1 | 156 | 169 | 225 |
| | 8 | 359 | 420 | 648 |
| | 64 | 398 | 418 | 713 |
| `yolo11n.pt` | 1 | 173 | 256 | 280 |
| | 8 | 550 | 1109 | 1032 |
| | 64 | 968 | 1256 | 1242 |
| `yolo11n-seg.pt` | 1 | 124 | 176 | 178 |
| | 8 | 321 | 495 | 476 |
| | 64 | 420 | 448 | 464 |

**With photos like these, small models gain nothing over `--cuda-graphs`**, which needs no packages. Their networks
alone are faster, 6.1 ms instead of 9.7 for 16 photos and `yolo11n.pt`, but the server is then limited by the work
around them. For `yolo11m.pt` it is 24.3 ms instead of 42.9.

**With photos of many proportions it is faster for small models too**, because `--cuda-graphs` covers only the usual
ones. `yolo11n.pt` with `--half` and 32 clients answered 1402 requests per second with `--tensorrt` and 869 with
`--cuda-graphs` on 128 photos from COCO.

On 130 photos the server found 1490 of the 1492 objects that it finds with `yolo11m.pt` without the option, 1312 of
1322 with `yolo11n.pt`, and 1250 of 1252 with `yolo11n-seg.pt`. The others have scores close to the threshold or
boxes that differ.

- **The first start takes longer.** TensorRT tries many ways to run the network on your GPU, 19 to 23 seconds for the
  models above, and the server keeps the result, an engine of 8 to 42 MB, in `~/.cache/anybatch/tensorrt`. The next
  start loads it in half a second. Other weights, `--imgsz`, `--half`, another GPU, or another version of a library need an engine of their own; old
  ones are not removed, so delete the folder if it grows.
- **The packages are large**: pip downloads 3.8 GB, and they take 4.7 GB on the disk. They are for Linux and need a driver
  for CUDA 13.
- **Photos of any proportions** in batches of up to 16 use the same engine. Larger batches run on PyTorch.
- Without `--half` it computes with 32-bit floats. `--cuda-graphs` has to be left out. Without an NVIDIA GPU
  `--tensorrt` only logs a warning.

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

Before each measurement the server is loaded for at least a second and until every client has got an answer, so a slow
model with many clients takes longer than `--seconds`. Requests that are only partly within the measurement count in
part for the throughput.

It prints throughput and latency, and what explains them:

| Column | What it tells |
|---|---|
| mean batch | Whether requests are batched at all |
| model busy | Near 100%: the model is the bottleneck. Lower: it waits for the CPU or for clients |
| CPU cores | What decoding and postprocessing cost the server |

To see what batching itself gives, compare with the same server started with `--max-batch-size 1`.

> [!TIP]
> Use inputs like those of your clients: images of one size batch better than real traffic.

## Tuning

`anybatch tune` looks for the best options by trying them on your machine:

```bash
anybatch tune yolo11n.pt photos/*.jpg --clients 32
anybatch tune model.joblib --input '[5.1, 3.5, 1.4, 0.2]' --clients 128
anybatch tune transformers --input "a great day" --weights ./my-classifier
```

First comes the model, then the files to send, then any options of `anybatch serve`. It starts the server many
times, each time with one more change, and keeps what helps. In the end it says what each option brings and prints
the commands to use. Here for `yolo11m.pt` and 128 photos from COCO, with 32 clients on an RTX 5060 Ti:

```
                                         What each option brings
┃ option               ┃  gain ┃ same answers ┃ advice                                                    ┃
│ --half               │ +145% │   125 of 128 │ turn on                                                   │
│ --tensorrt           │  +97% │   125 of 128 │ turn on                                                   │
│ --engine process     │   +0% │   128 of 128 │ leave off: makes no difference                            │
│ --api-server-count 2 │   +0% │   128 of 128 │ leave off: makes no difference                            │
│ --cuda-graphs        │  -46% │   125 of 128 │ leave off: --tensorrt is faster                           │
│ --fast-decode        │       │              │ not tried: the photos are small                           │
│ --imgsz              │       │              │ your choice: smaller is faster but misses small objects   │
│ --max-wait-ms        │       │              │ your choice: longer fills batches, shorter answers sooner │

The defaults are the best here: nothing that keeps the answers was at least 10% faster.

  anybatch serve yolo11m.pt

The fastest of all, +321%, with the same answers for 125 of 128 inputs:

  anybatch serve yolo11m.pt --half --tensorrt
```

A table of all servers that ran comes before it, with their latency, their batches, and under `same` how many
answers are those of the defaults.

**What it tries**

| Models | Options |
|---|---|
| All | [`--engine process`](production.md#several-api-servers), `--api-server-count`, and larger batches where they were full |
| `yolo` | `--half`, `--cuda-graphs`, `--tensorrt`, `--fast-decode` |
| `timm` | `--half`, `--fast-decode` |
| `easyocr` | `--half` |
| `paddleocr` | `--fast-decode` |
| `embeddings`, `rerank`, `transformers` | `--half`, `--compile`, `--no-packing`, `--prepare-ahead` |

Those that cannot help on your machine or with your files are left out, and the table says why. An option you give
yourself stays as it is: `--no-half` keeps 16-bit floats out of the search.

**Two recommendations.** Some options change the answers a little. So there is a command without `--half`,
`--fast-decode`, and `--tensorrt`, or any option that changed more than 2% of the answers in this run, and a second one if it is faster
with them. Every server answers your inputs, up to the first 200, and its answers are compared with those of the
server without the option. They are the same if the labels and texts are equal, scores differ by at most 0.05,
boxes overlap by at least 90%, and vectors have a cosine similarity of at least 0.999. This tells how much changes,
not whether it gets better or worse: for that, check the results on data with known answers. One answer in a hundred
can also differ by chance, because other requests shared the batch. Give at least 20 inputs, better 100.

**Combinations.** Trying all of them could take an hour. Instead, each option is added to the best server so far,
those that brought nothing are tried once more at the end, and each option of the winner is left out once. `gain`
is the difference to the same server without the option. Two options that help only together can be missed.

- A change is kept only if it answers at least 10% more requests than the best before it: less is
  noise. Gains near 10% can still give another answer in the next run.
- The defaults run once more at the end. If they are 10% faster or slower than at the start, something else
  uses the machine, and `tune` says not to rely on the result.
- It compares requests per second. `alone` is the latency of a single client: look at it if your
  clients rarely come together.
- Send inputs and a number of clients like those you expect. A different load has a different answer.
- Every try loads the model again and takes about 25 seconds in all. Expect 3 to 5 tries for a model of your own
  and up to about 20 for a preset on a GPU; the example above took 11, and 5 minutes. Stop other servers first, on a
  GPU above all, because they share its memory. Options and larger batches that do not work are reported as failed.
- It does not change `--max-wait-ms` or `--max-pending`, which trade latency for throughput: that
  choice is yours.
- A server that needs a key gets it from `--api-key` or `ANYBATCH_API_KEY`.

To see more, use `anybatch bench` and this table:

| You see | Try |
|---|---|
| The model is busy and batches reach the limit | A larger `--max-batch-size`, while memory allows and throughput grows |
| The model is busy and batches stay small under load | Check the key: many different image sizes split the queue. Resize to a few sizes before batching |
| The model is idle, but the CPU cores are busy | [`--fast-decode`](presets.md#large-photos) for large photos, smaller images, or more cores. For JPEG files, make sure OpenCV is installed |
| About one core is busy and the model is light | [`--api-server-count 2`](production.md#several-api-servers), several copies, or more inputs per request |
| Single requests are slow without load | A smaller `--max-wait-ms`; 0 suits models that are faster than the wait |
| Many 429 | More capacity. A larger `--max-pending` helps with short peaks but adds latency, not throughput |
| Memory grows with large images | A smaller `--max-decoded`. A 12-megapixel photo takes 36 MB decoded |

Limits can be set for one stage. Its name is in the metrics and in the log event `model_loaded`:

```bash
anybatch serve easyocr --max-batch-size recognize=128 --max-wait-ms 2
```

| Preset | Stages and their largest batch | `max_wait_ms` |
|---|---|---|
| `yolo` | `forward` 16; 32 for classification | 0 |
| `easyocr` | `detect` 1: [batches were no faster](#pages-of-easyocr-one-by-one), `recognize` 64 | 0 and 5 |
| `paddleocr` | `detect`, `orient`, `recognize` 1: [batches were slower](#on-a-gpu) | 0 |
| `timm` | `forward` 32 | 0 |
| `embeddings`, `rerank`, `transformers` | `forward` 32 texts of similar length (from 128 tokens on, within a quarter of a power of two), for `rerank` each a document with its query; on a GPU, all short texts count as similar: under 64 tokens for `embeddings`, under 32 for `transformers` with `--half` | 0 |
| `sklearn` | `forward` 1024 | 0 |
| `onnx` | `forward` 32, or that of `yolo`; 1 if the file allows no more | 5; 0 if one at a time, or for YOLO |

## What to expect

Batching pays off when the hardware runs a batch of 16 in much less time than 16 single inputs. That
is typical for GPUs and for vectorized CPU code such as scikit-learn. On 2 CPU cores it brings next to
nothing for YOLO and EasyOCR, because the cores are busy either way. PaddleOCR
gained nothing on 4 cores either.

Embeddings do gain on a CPU. With `multilingual-e5-small` on 4 cores and texts of 1 to 200 words, 32
clients got 135 requests per second, and 51 when the library was called for each request. A DistilBERT
classifier behaved the same: 90 against 47 with 32 clients.

### On a GPU

Requests per second on an RTX 5060 Ti with 16 CPU cores, against calling the library for each request
on the same server:

| Model | | 1 client | 8 clients | 32 clients |
|---|---|---:|---:|---:|
| `yolo11n.pt` | library | 198 | 241 | 239 |
|  | anybatch | 217 (1.1x) | 471 (2.0x) | 527 (2.2x) |
|  | `--half --tensorrt` | 440 (2.2x) | 1274 (5.3x) | 1355 (5.7x) |
| `yolo11m.pt` | library | 97 | 108 | 106 |
|  | anybatch | 104 (1.1x) | 153 (1.4x) | 147 (1.4x) |
|  | `--half --tensorrt` | 297 (3.1x) | 665 (6.1x) | 610 (5.7x) |
| `multilingual-e5-small` | library | 282 | 296 | 294 |
|  | anybatch | 349 (1.2x) | 935 (3.2x) | 1545 (5.3x) |
|  | `--half` | 365 (1.3x) | 1116 (3.8x) | 2588 (8.8x) |
| DistilBERT classifier | library | 464 | 483 | 476 |
|  | anybatch | 488 (1.1x) | 1074 (2.2x) | 1483 (3.1x) |
|  | `--half` | 567 (1.2x) | 1688 (3.5x) | 3134 (6.6x) |
| EasyOCR | library | 8.6 | 8.9 | 8.4 |
|  | anybatch | 7.8 (0.9x) | 17.4 (2.0x) | 17.5 (2.1x) |
|  | `--half` | 9.8 (1.1x) | 30.3 (3.4x) | 32.3 (3.8x) |
| PaddleOCR | library | 10.4 | 11.0 | 10.9 |
|  | anybatch | 14.5 (1.4x) | 19.6 (1.8x) | 19.8 (1.8x) |

These are means of two runs of 6 seconds for each number, on 29 December 2026; the two runs differed by up to 6%. The
inputs were 128 photos of COCO for YOLO, 200 texts of 1 to 200 words, and three drawn pages for OCR. The library ran
with its defaults, which are 32-bit floats. Other services held 9 of the 16 GB of memory but were idle. The tables
below are older and have other inputs, so do not compare them with this one.

**Waiting for a batch** did not pay off there, so `yolo`, `timm`, `embeddings`, and `transformers` do not
wait by default. Median latency of a single client, and requests per second of 32:

| Model | 1 client: 5 ms | 0 ms | 32 clients: 5 ms | 0 ms |
|---|---:|---:|---:|---:|
| `yolo11n.pt` | 11.1 ms | 8.4 ms | 533 | 578 |
| `multilingual-e5-small` | 8.9 ms | 2.9 ms | 688 | 686 |
| DistilBERT classifier | 7.8 ms | 2.2 ms | 702 | 691 |
| timm `resnet50` | 15.5 ms | 10.5 ms | 559 | 538 |

With 4 and 8 clients no wait was as fast or faster, up to run-to-run differences of about 10%.

**16-bit floats** (`--half`) answered 1.3 times more requests with 32 clients for YOLO, 1.6 times more for
the embeddings, 1.7 times more for DistilBERT, and 1.15 times more for `resnet50`. The results hardly changed:

| Model | Inputs | With 16-bit floats, against the library |
|---|---|---|
| DistilBERT classifier | 872 sentences of SST-2 | Same labels, accuracy 90.6% as before; scores differ by up to 0.005 |
| `multilingual-e5-small` | The same sentences | Another nearest neighbor for 1.6% of them |
| `bert-base-NER` | 500 sentences of CoNLL-2003 | Same entities, except for 1 sentence; scores differ by up to 0.003 |
| timm `resnet50` | 128 photos of COCO | Another class for 1 photo, as with 32-bit floats in batches; scores differ by up to 0.02 |
| `yolo11n.pt` | 128 photos of COCO | 645 of 651 boxes the same, with an overlap of at least 0.9; precision and recall as with 32-bit floats in batches; scores differ by up to 0.011 |

`--half` stays off by default; check it on your own data.

**timm and ONNX.** Without batches `resnet50` answered 259 requests per second with 32 clients, and 538
with them. `yolo11n.onnx` gained little from batches, 404 without them and 403 to 437 with them, so on a GPU serve
the `.pt` file, which answered 683 with the same two photos. Its boxes were those of the library, except for 1 of 651.

**Photos of many sizes** share fewer batches, because only images of one shape fit into one. With 128 photos
of COCO, which have 20 shapes after resizing, and 32 clients:

| Model | Requests per second | With `--half` |
|---|---:|---:|
| `yolo11n.pt`, photos of one shape | 627 | not measured |
| `yolo11n.pt`, 20 shapes | 548 | 467 |
| `yolo11n-seg.pt`, 20 shapes | 223 | not measured |
| `yolo11m.pt`, photos of one shape | 139 | not measured |
| `yolo11m.pt`, 20 shapes | 139 | 226 |

The 548 are from 25 minutes of load. The others were measured for 6 seconds soon after the start, when
`yolo11n.pt` with 20 shapes gave only 458, so 467 is probably too low as well: with 64 clients, measured
later in the same run, it was 639. Padding every photo to a square fills the batches, but changes about
11% of the boxes against the library, so the preset does not do it.

**Large photos** are limited by decoding, not by the GPU: with 12 megapixels `yolo11n.pt` answered 162
requests per second for 8 clients, 158 for 32, and 127 for 64. The network sees 640 pixels anyway, so
shrink photos before sending them if you can, or turn on [`--fast-decode`](presets.md#large-photos). With it,
`yolo11n.pt` answered 1.6 to 2.1 times more requests with such photos on this machine, and `resnet50` about 3 times
more.

**PaddleOCR** is slower with batches than without them, at any load. Pages per second for drawn English
pages:

| | 1 client | 4 clients | 8 clients | 32 clients |
|---|---:|---:|---:|---:|
| RapidOCR called for each request | 9.5 | 12.2 | 11.5 | 10.8 |
| anybatch, batches of up to 4 pages, 32 lines to read, and a 5 ms wait | 10.8 | 13.5 | 15.8 | 15.8 |
| anybatch without batches, the default | 16.7 | 23.2 | 23.3 | 22.0 (2.0x) |

So the preset does not batch by default; `--max-batch-size` turns batches on. The text of 12 such pages was
the same on the GPU, with and without batches, as on a CPU. Russian has not been compared on a GPU.

**Embeddings** got faster with a change of the preset. With 100 sentences of SST-2, `multilingual-e5-small`
answers 1984 requests per second with 32 clients and 2352 with 64, against 1600 and 1788 before; with
`--half`, 3108 and 3947 against 1871 and 2232.

**Classification and entities** got faster as well. Requests per second before and after, for 100 sentences
of SST-2 and of CoNLL-2003:

| Model | 32 clients: before | after | 64 clients: before | after |
|---|---:|---:|---:|---:|
| DistilBERT classifier | 1880 | 2058 | 2197 | 2273 |
| DistilBERT classifier, `--half` | 2753 | 3419 | 3003 | 3865 |
| `bert-base-NER` | 760 | 1085 | 956 | 1297 |
| `bert-base-NER`, `--half` | 976 | 2370 | 1117 | 2654 |

**Rerankers and Qwen3-Embedding.** Requests per second, with 20 documents in a request for the rerankers and one
text for the embeddings. The library was called for one request after another, without a server:

| Model | Clients | Texts | Library | anybatch | with `--half` |
|---|---:|---|---:|---:|---:|
| `ms-marco-MiniLM-L6-v2` | 8 | first sentences | 149 | 199 | 322 |
| | 8 | abstracts | 25 | 28 | 97 |
| `bge-reranker-v2-m3` | 8 | first sentences | 8.7 | 10 | 39 |
| | 8 | abstracts | 0.6 | not measured | 5.6 |
| `Qwen3-Reranker-0.6B` | 8 | first sentences | 8.9 | 9.9 | no gain |
| | 8 | abstracts | 0.8 | 1.5 | no gain |
| `Qwen3-Embedding-0.6B` | 64 | first sentences | 82 | 486 | no gain |
| | 32 | abstracts | 61 | 62 | no gain |

The library already puts the documents of one request into a batch, so with 32-bit floats sharing batches
between requests adds little; `--half` is what helps MiniLM and BGE. The weights of the Qwen models have
16 bits to begin with. The 28 were measured before the change for long texts described below.

With 50 claims of SciFact and 20 abstracts for each, MiniLM and BGE gave the scores of the library, and with
`--half` the best document was the same for every claim. The scores of Qwen3-Reranker depend on the batch, in the
library too: the best document differed for 1 claim of 50, and nDCG@10 was 0.90 either way. With Qwen3-Embedding
the cosine to the vectors of the library was at least 0.9996.

**Long texts** gain little from large batches, because one text of 500 tokens already keeps the GPU busy with a model
like Qwen3 or BGE, and padding is wasted work. So from 128 tokens on, only texts within a quarter of a
power of two share a batch. Against groups of a whole power of two, with abstracts of about 300 tokens:

| Model | 1 client: before | after | 8 clients: before | after | 32 clients: before | after |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-Embedding-0.6B` | | | 55 | 62 | 43 | 62 |
| `Qwen3-Reranker-0.6B` | 1.8 | 2.5 | 1.1 | 1.5 | | |
| `bge-reranker-v2-m3`, `--half` | 4.9 | 5.8 | 4.4 | 5.6 | | |
| `ms-marco-MiniLM-L6-v2`, `--half` | 59 | 55 | 84 | 97 | | |
| `multilingual-e5-small`, `--half` | | | 640 | 594 | 658 | 692 |

Small models lose up to 7% with few clients, because their batches get smaller.

**A process of its own for the engine** brought 12% to 16% for the texts with two API servers and 32 or 64
clients, and nothing beyond noise for YOLO with 32. For the faster embeddings it was 11% with 32 clients
and 30% with 64.

**EasyOCR** got faster, and needs 2.1 GB of memory instead of 6.3 for scans of
1240x1754: see the next two sections.

### EasyOCR with 16-bit floats

Requests per second without `--half` and with it, on an RTX 5060 Ti, for drawn pages with the noise of a scanner:

| Pages | 1 client | With `--half` | 8 clients | With `--half` | 32 clients | With `--half` |
|---|---:|---:|---:|---:|---:|---:|
| 600x800, 10 lines | 11.2 | 13.8 | 22.6 | 37.6 | 24.9 | 46.1 |
| 1240x1754, 28 lines | 2.8 | 3.5 | 6.2 | 10.4 | 6.0 | 11.6 |

With `--half` these are means of two runs, without it single ones, of 6 to 25 seconds. The server took 1.2 GB of
memory instead of 2.1.

The text hardly changed: 1047 of 1050 lines were the same, on these 48 pages and 128 photos of COCO. Most scores
differ little, but about 1 line in 100 got a score up to 0.26 higher or lower with the same text. The score of
EasyOCR leaves out the steps where the network sees no character. Where "no character" and a character are
equally likely, the smallest difference decides whether the step counts. With 32-bit floats scores also jumped
like that between two runs, but less often. Keep this in mind when you filter by `min_score`.

### Pages of EasyOCR one by one

Lines of all pages are read together, but the network that finds them takes one page at a time. A page took as long
in a batch as alone, 86 ms for a scan of 1240x1754 with `--half` on an RTX 5060 Ti, and batches need more memory.
Pages per second and memory of the server for such scans, by the largest batch of pages:

| Pages at once | 8 clients | 32 clients | Memory | `--half`, 8 clients | `--half`, 32 clients | Memory |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 5.6 | 5.2 | 6.3 GB | 8.8 | 8.2 | 4.8 GB |
| 2 | 5.8 | 5.5 | 5.8 GB | 8.8 | 8.4 | 2.6 GB |
| 1, the default | 5.9 | 6.0 | 3.6 GB | 9.1 | 10.0 | 1.5 GB |

After that the network that finds lines got another memory layout, `channels_last`. For such a scan it takes 70 ms
instead of 86 with `--half`, and as long as before without it. Together, both changes gave 32 clients with `--half` 1.4
times more scans per second, 11.6 instead of 8.2, and 1.1 times more pages of 600x800.

For pages of 600x800 the size of the batch made no difference in speed. `--max-batch-size detect=4` brings batches
back.

To compare a preset with calling its library for each request, run this in a clone of the repository:

```bash
uv run --all-extras --no-extra tensorrt python benchmarks/compare.py yolo --options=--half
uv run --all-extras --no-extra tensorrt python benchmarks/compare.py easyocr
uv run --all-extras --no-extra tensorrt python benchmarks/compare.py paddleocr
uv run --all-extras --no-extra tensorrt python benchmarks/compare.py embeddings
uv run --all-extras --no-extra tensorrt python benchmarks/compare.py transformers
```
