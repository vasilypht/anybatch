# anybatch development instructions

Inference server for models that are not LLMs: OCR, YOLO, classifiers, classic ML. It batches
concurrent requests the way vLLM does for LLMs. Published as a Python package and run as a
service, one model per process.

## Skills

- Apply the `python-development` skill for Python implementation, refactoring, and review.
- Apply the `ml-inference` skill when adding or changing a model preset, batching, or anything
  measured by a benchmark. A batched result must be compared with the reference library's.
- Apply the `discuss-project-decisions` skill whenever a design or implementation choice has more
  than one reasonable option.
- Apply the `commit-messages` skill for commit messages and pull request descriptions.
- Apply the `code-documentation` skill when writing or changing docstrings and comments.
- Skills are copied from `https://github.com/vasilypht/ai-development-skills`; the version is in
  `.agents/skills/VERSION`. Change them there, not in this repository.

## Layout

| Path | What lives there |
| --- | --- |
| `src/anybatch/model.py` | Public API for model authors: `Model`, `Params`, `@batched`. |
| `src/anybatch/annotations.py` | Reading types from the signatures of a model. |
| `src/anybatch/batcher.py` | Batch formation for one stage. Knows nothing about threads. |
| `src/anybatch/engine.py` | Threads, admission, timeouts, shutdown. |
| `src/anybatch/inputs.py` | Decoding and checking of inputs; `ab.Image`. |
| `src/anybatch/remote.py` | `ab.remote`: a model that calls models on other servers. |
| `src/anybatch/serving.py` | `ab.serve` and `ab.create_app`; the CLI uses them too. |
| `src/anybatch/config.py` | Settings from code, YAML, `ANYBATCH_*`, and the command line; `ab.Config`. |
| `src/anybatch/server/` | HTTP API, request parsing, background jobs, API keys, logs, metrics, traces. |
| `src/anybatch/server/backend.py` | What the HTTP API needs from a model, in this process or in another one. |
| `src/anybatch/server/processes.py`, `channel.py` | `--engine process`, `--api-server-count`: the processes and the calls between them. |
| `src/anybatch/server/playground/` | The page at `/playground`: plain HTML, CSS, and JS, no build step. |
| `src/anybatch/presets/` | Ready-made models. Imported only when served; each needs its extra. |
| `src/anybatch/presets/yolo_graphs.py`, `yolo_tensorrt.py` | Faster ways to run a YOLO network: CUDA graphs, and TensorRT with its engines on the disk. |
| `src/anybatch/presets/speech_networks.py` | Silero VAD in one call per recording, and RNN-T decoding of a whole batch. |
| `src/anybatch/detection.py` | Choosing a preset by the contents of a file or a folder, without unpickling it. |
| `src/anybatch/loading.py`, `cli.py` | `anybatch serve`: finding the model, options. |
| `src/anybatch/console/` | `anybatch run`: a model in the terminal, without a server; prompt, progress bars, saved results. |
| `src/anybatch/banner.py` | The logo and addresses that `serve` and `run` show on a terminal, never in a log or a pipe. |
| `src/anybatch/bench.py` | Load generator behind `anybatch bench`. |
| `src/anybatch/tune.py` | `anybatch tune`: tries options of the server and the preset and keeps the fastest. |
| `src/anybatch/switches.py` | Which options of each preset `tune` tries. Add a new one here. |
| `src/anybatch/agreement.py` | Whether two answers say the same; `tune` reports it for each option. |
| `client/` | The package `anybatch-client`: `Client`, `AsyncClient`, typed results. Imports nothing from `anybatch`. |
| `docs/` | Documentation for users, one page per topic; `docs/README.md` is the index. |
| `docs/index.md`, `website/`, `zensical.toml` | The site at https://vasilypht.github.io/anybatch: its home page, look, and menu. The other pages are those of `docs/`; add a new one to the menu. |
| `Dockerfile` | Images with chosen presets, for the CPU or NVIDIA GPUs; `docs/docker.md`. |
| `benchmarks/` | `compare.py`: presets against calling the libraries for each request. |
| `examples/` | Models that run without weights; `tests/unit/test_examples.py` runs them. |
| `examples/monitoring/` | A server with Prometheus and Grafana in Compose, and the dashboard `grafana/anybatch.json`; `tests/unit/test_dashboard.py` checks the names of its metrics. |
| `tests/integration/` | Presets on real weights, compared with the original libraries. |
| `tests/unit/` | Unit tests. Batcher tests use the virtual clock from `conftest.py`. |
| `tools/readme_banner.py` | Draws `docs/images/banner.png` and `banner-dark.png`. |
| `tools/check_wheels.py` | Checks built wheels in a clean environment; run by the release workflow. |
| `.github/workflows/release.yml` | Publishes both packages to PyPI when a GitHub release is published. |
| `.github/workflows/docker.yml` | Publishes the images to Docker Hub when a GitHub release is published; tries them when a pull request changes the build. |
| `.github/workflows/site.yml` | Publishes the site after a merge to `main`. |

## Commands

| Task | Command |
| --- | --- |
| Set up | `uv sync --all-extras --no-extra tensorrt` (without the extras, Pyright cannot check the presets; `tensorrt` takes 3.8 GB, and the tests use a fake) |
| Run locally | `uv run anybatch serve examples/two_stages.py` |
| Try a model without a server | `uv run anybatch run examples/two_stages.py` |
| Format and lint | `uv run ruff format && uv run ruff check` |
| Type check | `uv run pyright` |
| Docstring check | `uv run pydoclint src client/src examples tools benchmarks` |
| Tests and doctests | `uv run pytest` |
| Tests on the lowest versions of dependencies | `uv venv /tmp/lowest && echo "tensorrt-cu13; sys_platform == 'never'" > /tmp/overrides.txt && uv pip install -p /tmp/lowest --resolution lowest-direct --all-extras --overrides /tmp/overrides.txt --group dev -r pyproject.toml && uv pip install -p /tmp/lowest --no-deps -e .`, then `/tmp/lowest/bin/python -m pytest -W default`, also with `-m integration`. Run it when raising or lowering a version in `pyproject.toml` |
| Presets on real weights | `uv run pytest -m integration` (downloads about 100 MB once) |
| Benchmark on a GPU | `uv run --all-extras --no-extra tensorrt python benchmarks/compare.py yolo` (or `easyocr`, `paddleocr`, `embeddings`, `transformers`, `speech`) |
| Release | Set the same version in both `pyproject.toml` files, run `uv lock`, merge, and publish a GitHub release with the tag `v<version>` |
| Preview the site | `uv run --group docs zensical serve`; `zensical build --strict` checks the links between pages |
| Redraw the banner | `uv run python tools/readme_banner.py` |

## Project decisions

Implemented:

- The core imports neither a model runtime nor FastAPI, so it is testable without a GPU.
- Batched methods run in the single thread that loaded the model, one batch at a time.
- Within a batch, requests take turns; overdue items go before full batches of other keys.
- `Model` has no `preprocess` or `postprocess` hooks: `run` with `self.offload` covers them in
  plain, typed code.
- The input type and `Params` of a model come from the signatures of `run` and `forward`. Brackets,
  `Model[Image, OcrParams]`, are optional: they type `engine.infer(...)` for a checker. A clear
  contradiction between the two stops the start.
- One model per service: `anybatch serve <model>` runs one model on one port, so there is no
  multi-model config.
- The server calls the engine only through `infer_many(inputs, params)`. Inputs, parameters, and
  outputs must stay serializable, so that the engine can move to a subprocess.
- The API is OpenAI-style, not OpenAI-compatible: `model` and `input` in, `data` out,
  milliseconds in `timings`. Every response has `usage` with the number of `inputs`; models that
  work with tokens will add token counts to it, named as in OpenAI's API.
- The engine runs in a thread by default, or in a process of its own (`--engine process`), with one
  or several API servers in front of it (`--api-server-count`, which implies it). Both wrap the same
  engine code and pass the same tests; `bench` results decide the default. API servers never import
  the model.
- Queued images stay compressed, and the number of decoded images is bounded: a 12 MP photo
  takes 36 MB decoded.
- Logs go to stdout via structlog: readable lines by default, JSON with `--log-format json` for
  production. Errors, 429s and slow requests are always logged,
  successful ones are sampled at 1% (`--access-log-sample`). Never log images, recognized text,
  or keys; exception messages only at debug level. `request_id` is never a metric label.
- `/v1/rerank` takes `query` and `documents` and answers with `results`, as Cohere and Jina do,
  because existing clients expect it.
- `box` is always `[x1, y1, x2, y2]`; four-point OCR regions use `polygon`.
- A preset must give the same results as the library it is built on. Its test compares them, with
  several requests in a batch.
- `ultralytics` (AGPL-3.0) is an optional extra, never a core dependency.
- The ready-made Docker images hold all presets. One gets images of its own only if its license binds
  those who do not use it (`yolo`), it needs other hardware (CPU and GPU), or its packages conflict
  with the others. What is large and needed by few, such as TensorRT, is left to build by hand.
- Model files are trusted input from the operator. The API never loads models.
- The Python client is a separate package, `client/` (`anybatch-client`), that imports nothing
  from `anybatch`: applications that call a server must not install one.

Agreed for the parts that are not written yet:

- Image URLs in `input` will be off by default and need a domain allowlist, to prevent SSRF.

## Ask before changing

- The public API for model authors and the HTTP API.
- Dependencies of the core.
- CI and release configuration.
