# Roadmap

What is done, and what comes next.

| | |
|---|---|
| ✅ | Batching engine and the model API |
| ✅ | HTTP server and `anybatch serve`: OpenAI-style API, Prometheus metrics, logs for people or in JSON |
| ✅ | Presets: YOLO, EasyOCR, PaddleOCR, image classifiers from timm, text embeddings, rerankers, BERT for classification and NER, speech to text with GigaAM, scikit-learn and boosting |
| ✅ | ONNX: YOLO and any model that takes tensors |
| ✅ | `anybatch bench` and a comparison with calling the libraries directly |
| ✅ | `anybatch tune`: the fastest options for a model, found by measuring, and how much each changes the answers |
| ✅ | A dashboard for Grafana, and a Compose file that starts it together with Prometheus |
| ✅ | Tracing with OpenTelemetry: decoding, queue, and stages of each request |
| ✅ | API keys: one for everybody, or one per client that can be revoked without a restart |
| ✅ | Background jobs that survive a restart, stored in SQLite; `submit` in the Python client |
| ✅ | Background jobs in Redis, shared by several servers |
| ✅ | Python client library: typed results and async calls instead of raw HTTP |
| ✅ | Playground: try the served model by hand in the browser |
| ✅ | `anybatch run`: a console for trying a model without a server, and results in JSONL |
| ✅ | An engine in a process of its own, with one or several API servers: `--engine process`, `--api-server-count` |
| ✅ | Images for the CPU and for GPUs on Docker Hub, and a Dockerfile to build your own |
| ⏳ | Several GPUs |

## Speed

What can make the server faster, the most valuable first. The order weighs the expected gain, how many
models get it, and the work it takes. Figures marked *measured* come from an RTX 5060 Ti with 16 CPU cores;
the rest are guesses until a prototype has been measured. Items 1 to 3 and 5 to 7 are done, item 2 for texts only.

Small models leave the GPU idle: with `--half` and many clients it was busy about 40% of the time for
`multilingual-e5-small` and 57% for `yolo11n.pt` (*measured*). Items 1, 2, and 8 are for them. BGE, Qwen3, and
`yolo11m.pt` keep it busy 90% to 100% of the time, so only less work on the GPU itself helps: items 3 to 5.

| | What | For | What to expect |
|---:|---|---|---|
| 1 | ✅ **Prepare the next batch while the GPU computes the current one** | `yolo` and `timm`; `--prepare-ahead` for texts | 14% to 20% more requests per second for `yolo11n.pt` with `--half` and 64 clients (*measured*). Nothing for `resnet18` and `resnet50` from timm, -1% to +1% (*measured*). Text models gained at most 6% and lost as much with few clients, so it is off for them by default: `multilingual-e5-small` waits for operations to start, which is item 2 |
| 2 | ✅ **`torch.compile` and CUDA graphs** for texts: [`--compile`](batching.md#compiled-networks). With `--half`, `multilingual-e5-small` takes 2.3 ms for 1 text and 2.9 ms for 32 (*measured*): most of it is starting operations | `embeddings`, `rerank`, `transformers`; in `yolo`, graphs without the compiler: [`--cuda-graphs`](batching.md#cuda-graphs-of-yolo). `timm` gained nothing from them | With `--half`, 2 times more requests per second for `multilingual-e5-small` with up to 8 clients and 1.4 times more with 64; 1.2 times more for MiniLM and DistilBERT with 64, but 12% fewer for DistilBERT with one client (*measured*). With `--cuda-graphs`, `yolo11n` answered 1.5 times more requests with one client, 2 times more with 8, and 1.3 times more with 64 (*measured*). Not done: `torch.compile` for one fixed shape took 5.7 ms instead of 8.7 for 16 images of `yolo11n`, but 4 to 9 seconds of the start for each shape (*measured*) |
| 3 | ✅ **[Batches without padding](batching.md#batches-without-padding)**, limited by the number of tokens rather than texts | `embeddings`, `rerank`, `transformers`, with `--half` on an NVIDIA GPU | For texts of mixed length, 1.2 to 3 times more requests per second for rerankers and up to 1.3 times more for embeddings and a DistilBERT classifier. `multilingual-e5-small` lost 17% with 8 clients and gained 32% with 64; `bert-base-NER` gained 7% and 28% (*measured*) |
| 4 | **TensorRT**. ✅ Done for `yolo`: [`--tensorrt`](batching.md#tensorrt-for-yolo) | `yolo`, then `timm` and `onnx` | 1.4 to 1.8 times more requests per second for `yolo11m` with `--half`. `yolo11n` answered as many as with `--cuda-graphs`, although its network alone took 1.6 times less time (*measured*) |
| 5 | ✅ **[Compute the instruction and the query once](batching.md#common-beginnings)** for all documents of a batch | Qwen3-Reranker, with `--half` on an NVIDIA GPU | 2.5 to 3.3 times more requests per second for documents of 5 to 20 words, 1.9 to 2.6 times for 30 to 80 words, and 1.7 to 2 times for a mix of 5 to 350 words (*measured*) |
| 6 | ✅ **Decode large JPEG files at a reduced size**: [`--fast-decode`](presets.md#large-photos), an option, because the pixels change slightly. Decoding on the GPU is not worth it: 255 photos per second at the full size, against 514 at half of it on 16 CPU cores (*measured*) | `yolo`, `timm`, `paddleocr` | With 12 megapixels, 1.6 to 2.2 times more requests per second for `yolo`, 2.9 to 3.4 times for `resnet50`, and 1.1 to 1.2 times for `paddleocr` with up to 8 clients (*measured*) |
| 7 | ✅ **[`--half` for EasyOCR](batching.md#easyocr-with-16-bit-floats)** | `easyocr` | 1.2 times more requests per second with one client, 1.7 times with 8, and 1.9 times with 32 (*measured*) |
| 8 | **Resize and normalize images on the GPU** or with faster code than Pillow | `timm`, `yolo` | `resnet50` with `--half` kept the GPU only about 40% busy (*measured*). Has to give the pixels of the library |
| 9 | **Smaller batches and another memory layout** (`channels_last`) for convolutions. ✅ The layout is done for `yolo`, `timm`, and `easyocr`, which also [finds lines on one page at a time](batching.md#pages-of-easyocr-one-by-one) | `yolo`, `timm`, `easyocr` | With the layout, the networks alone took 21% less time for `yolo11n` and 32% less for `resnet50` on 16 images (*measured*). The server with `yolo11n` answered only 1% to 4% more requests, within the noise (*measured*). `yolo11n.pt` was 9% faster with batches of 8 than of 16 (*measured*). With both changes and `--half`, `easyocr` answered 1.1 to 1.4 times more requests (*measured*) |
| 10 | **Less work around ONNX Runtime**: 16-bit files, outputs kept on the GPU between steps | `onnx`, `paddleocr` | Unknown. `yolo11n.onnx` is slower than the `.pt` file now: 404 against 683 requests per second (*measured*) |
| 11 | **Models for the CPU**: ONNX or OpenVINO with 8-bit integers | `embeddings`, `rerank`, `transformers` | Unknown. Changes the results, so only as an option |
| 12 | **A cheaper HTTP path**: binary requests and answers, tokenizing in the API servers | Fast models: `sklearn`, small texts | `--api-server-count 2` already gives 74% for a light scikit-learn model (*measured*), so this path is their limit |
| 13 | **Compiled trees** instead of calling the library | `sklearn` with boosting and forests | Unknown; matters only after item 12 |
| 14 | **A cache of answers** to repeated inputs, off by default | `embeddings`, `rerank` | Depends on how often inputs repeat |
| 15 | **8-bit floats** (FP8) on new GPUs | Large text models | Unknown. Changes the results |

Several GPUs, in the table above, multiply the throughput rather than speed up one GPU.

### More ideas

Written down so as not to lose them, in no particular order. None has been checked: some will bring nothing,
and some change the results, so they would be options.

**GPU**

- Copy inputs from pinned memory without waiting (`pin_memory`, `non_blocking`), and copy in a CUDA stream
  of its own.
- `cudnn.benchmark` for networks whose inputs have few shapes, and TF32 for 32-bit floats.
- `bfloat16` next to `--half`, for models that lose accuracy in 16-bit floats.
- 8-bit integers for convolutional networks, through TensorRT.
- Two batches at a time on one GPU, in two CUDA streams or in several processes with MPS.
- Keep the anchors of YOLO for each shape: ultralytics builds them again whenever the shape of a batch changes.
- Warm up on typical sizes and lengths at the start, so that the first requests are not slow.
- Reuse the memory of input batches instead of allocating it each time.
- AMD GPUs and Apple chips: PyTorch supports them, but no preset has been tried there.

**Images**

- NMS on the GPU, for a whole batch at once.
- Masks of segmentation on the GPU: `yolo11n-seg.pt` answers less than half as many requests as `yolo11n.pt`.
- Similar shapes in one batch with a little padding, as an option: it changes some of the boxes.
- Skip decoding for clients that send ready pixels.
- Cut large photos into tiles and put the tiles into one batch, for small objects.
- Skip video frames that hardly differ from the previous one, and answer with its result.
- Merge similar tokens in vision transformers (ToMe), for `timm`.

**OCR**

- Lines of similar width in one batch for EasyOCR on a GPU, if the text stays the same.
- Start reading the lines of a page before all of them are cut out.
- Run detection and reading at the same time, in two CUDA streams.
- TensorRT for PP-OCR.
- Read the characters from the output of the network on the GPU, or with faster code.
- A smaller page for detection when the text is large.

**Texts**

- Compute equal texts of a batch, or of the requests in flight, only once.
- Remember the tokens of repeated texts, such as the query of a reranker.
- Tokenize many texts of a request with one call.
- Keep the documents of one query in one batch, so that the query is computed fewer times. With short documents
  Qwen3-Reranker answered 54 requests per second with 8 clients, but 40 with 32 (*measured*).
- Cut long documents into parts on the server and combine the results.
- Drop most documents with a small reranker and score the rest with a large one.
- Leave out the last layers of a model, for models trained for it.
- Drop unimportant words of a document before scoring it, for rerankers trained for it.

**Batching**

- A wait that follows the load: none when requests are rare, a little when they come often.
- Choose the size of a batch by the time it takes, measured while the server runs, and by free memory.
- Different limits for short and long inputs.
- Priorities of requests. Now only background jobs give way to the others.
- Refuse a request early if it cannot finish before its timeout.
- Put the requests with the nearest deadline first.

**CPU and classic models**

- Choose the number of threads of PyTorch, ONNX Runtime, and OpenCV together, so that they do not compete.
- Several batches at a time for models that release the GIL.
- Boosting on a GPU, for large batches.
- Intel's extension for scikit-learn.
- `bfloat16` on processors that support it.
- Bind the threads to cores and to the memory next to them (NUMA), on servers with several processors.

**Server**

- Shared memory between the processes instead of a socket and pickle, for images above all.
- Python without the GIL, when the libraries support it.
- HTTP and the queue in Rust, with the models still in Python.
- HTTP/2 or gRPC for clients that send many small requests.
- `uvloop` once more: it was no faster on 2 cores.

**Start**

- Keep compiled models and TensorRT engines on the disk between starts.
- Load `safetensors` straight to the GPU.
- Import fewer libraries.

**Models**

- A small model for all inputs and a large one only for those it is unsure of.
- Several heads or LoRA adapters on one shared base, computed in one batch.
- A guide to smaller models: distillation, and pruning with training afterwards.
- Several models that take turns on one GPU, with idle ones moved to the main memory. This goes against
  one model per service, so it has to be decided first.

### Not planned

- **Continuous batching and paged attention**, as in vLLM. They are for models that generate text token by token.
- **A rewrite of the whole server and the models in Rust or C++.** Models are written in Python, which is what
  makes adding one easy. Items 1, 2, and 12 go after the same overhead.
