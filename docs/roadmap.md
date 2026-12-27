# Roadmap

What is done, and what comes next.

| | |
|---|---|
| ✅ | Batching engine and the model API |
| ✅ | HTTP server and `anybatch serve`: OpenAI-style API, Prometheus metrics, logs for people or in JSON |
| ✅ | Presets: YOLO, EasyOCR, PaddleOCR, image classifiers from timm, text embeddings, rerankers, BERT for classification and NER, scikit-learn and boosting |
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
