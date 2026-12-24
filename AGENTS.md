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
| `src/anybatch/batcher.py` | Batch formation for one stage. Knows nothing about threads. |
| `src/anybatch/engine.py` | Threads, admission, timeouts, shutdown. |
| `examples/` | Models that run without weights; `tests/unit/test_examples.py` runs them. |
| `tests/unit/` | Unit tests. Batcher tests use the virtual clock from `conftest.py`. |
| `tools/readme_banner.py` | Draws `docs/images/banner.png`. |

## Commands

| Task | Command |
| --- | --- |
| Set up | `uv sync` |
| Format and lint | `uv run ruff format && uv run ruff check` |
| Type check | `uv run pyright` |
| Docstring check | `uv run pydoclint src examples tools` |
| Tests and doctests | `uv run pytest` |
| Redraw the banner | `uv run --with pillow python tools/readme_banner.py` |

## Project decisions

Implemented:

- The core imports neither a model runtime nor FastAPI, so it is testable without a GPU.
- Batched methods run in the single thread that loaded the model, one batch at a time.
- Within a batch, requests take turns; overdue items go before full batches of other keys.
- `Model` has no `preprocess` or `postprocess` hooks: `run` with `self.offload` covers them in
  plain, typed code.

Agreed for the parts that are not written yet:

- One model per service: `anybatch serve <model>` runs one model on one port, so there is no
  multi-model config.
- The server calls the engine only through `engine.infer(input, params)`.
- The engine runs in a thread (`--engine thread`, default) or a subprocess (`--engine process`).
  Both wrap the same engine code and pass the same tests; `bench` results decide the default.
- The API is OpenAI-style, not OpenAI-compatible: `model` and `input` in, `data` out,
  milliseconds in `timings`. `usage` is reserved for tokens.
- `box` is always `[x1, y1, x2, y2]`; four-point OCR regions use `polygon`.
- Queued images stay compressed, and the number of decoded images is bounded: a 12 MP photo
  takes 36 MB decoded.
- Image URLs in `input` are off by default and need a domain allowlist, to prevent SSRF.
- Logs are JSON on stdout via structlog. Errors, 429s and slow requests are always logged,
  successful ones are sampled at 1% (`--access-log-sample`). Never log images, recognized text,
  or keys. `request_id` is never a metric label.
- Model files are trusted input from the operator. The API never loads models.
- `ultralytics` (AGPL-3.0) is an optional extra, never a core dependency.

## Ask before changing

- The public API for model authors and, once it exists, the HTTP API.
- Dependencies of the core.
- CI and release configuration.
