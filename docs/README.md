# anybatch documentation

anybatch serves models that are not LLMs: OCR, detection, classifiers, classic ML. One server runs
one model and batches the requests that are in flight. These pages are easier to read on
[the site](https://vasilypht.github.io/anybatch/), which has a search.

| Page | Read it to |
|---|---|
| [Getting started](getting-started.md) | install anybatch, try a model in the terminal, serve it, and send the first request |
| [Examples](examples.md) | see short examples and choose a longer one |
| [Serve YOLO as an API](serve-yolo.md) | find objects in photos and videos |
| [PaddleOCR as an API](serve-paddleocr.md) | read text in images and PDF files |
| [Embeddings and reranking for search](semantic-search.md) | search by meaning, for a site or for RAG |
| [Serve a PyTorch model](serve-pytorch.md) | serve a network of your own with batching |
| [Presets](presets.md) | serve YOLO, EasyOCR, PaddleOCR, timm, sentence-transformers, GigaAM, scikit-learn, or ONNX models without writing code |
| [Writing a model](writing-models.md) | serve a model of your own |
| [Pipelines of several models](pipelines.md) | connect models on several servers, such as YOLO and OCR |
| [HTTP API](http-api.md) | look up requests, responses, and errors |
| [Background jobs](background-jobs.md) | process many inputs without waiting for the answer |
| [Running in production](production.md) | look up options, and set up API keys, logs, metrics, tracing, and scaling |
| [Docker](docker.md) | run a ready-made image, with Compose too, or build one, for the CPU or a GPU |
| [Batching and tuning](batching.md) | understand how batches form, measure a server, and tune it |
| [Python client](https://github.com/vasilypht/anybatch/blob/main/client/README.md) | call a server from Python with typed results |
| [Roadmap](roadmap.md) | see what is done and what comes next |

Models that run without weights are in [examples](https://github.com/vasilypht/anybatch/tree/main/examples). A running server documents the
parameters of its own model at `/docs`, and has a page for trying it at `/playground`.
