# Writing a model

You write a model as if it served one request; the engine batches the calls of all requests in flight.
Start at the simplest level that fits. The next one adds to it and changes nothing you already wrote.

| Level | You write | Good for |
|---|---|---|
| [One stage](#one-stage) | `load` and a batched `forward` | classifiers, scikit-learn, embeddings |
| [Request parameters](#request-parameters) | a `Params` class and `run` | a threshold for each request |
| [Several stages](#several-stages) | more `@ab.batched` methods | OCR, detect-then-classify |
| [Models on other servers](#models-on-other-servers) | `ab.remote` in `__init__` | YOLO and OCR that scale separately |

anybatch does not care what runs inside a method: PyTorch, ONNX Runtime, scikit-learn, or plain Python.
The examples here are toys that run anywhere; [Serve a PyTorch model](serve-pytorch.md) has a real network.

## One stage

```python title="spam.py" hl_lines="12 13"
import re

import anybatch as ab


class Spam(ab.Model):
    task = "classify"

    def load(self) -> None:
        self.words = {"free", "money", "winner"}  # a real model reads its weights here

    @ab.batched(max_batch_size=32, max_wait_ms=5)
    def forward(self, texts: list[str]) -> list[float]:
        return [len(self.words & set(re.findall(r"\w+", text.lower()))) / 3 for text in texts]
```

```bash
anybatch serve spam.py
curl localhost:8000/v1/classify -H "Content-Type: application/json" -d '{"input": "Free money"}'
```

- `task` becomes the endpoint, `/v1/classify`. Use a known name (`detect`, `segment`, `classify`,
  `predict`, `ocr`) or invent one: `task = "depth"` is served at `/v1/depth`.
- `load` runs once before the first request. Read weights here rather than in `__init__`, because it
  runs in the thread that will use them.
- `forward` takes a list and returns one result per item, in the same order.

With several models in a file, name the class: `anybatch serve models.py:Spam`. An installed module
works too: `anybatch serve my_package.models:Spam`.

### Rules for batched methods

- Write a plain `def`, not `async def`. All batched methods of a model run in one thread, one batch
  at a time, so they need no locks.
- Items of one batch come from different requests and may have different parameters. Apply parameters
  in `run`, or send them along with each item.

> [!IMPORTANT]
> A method that fails is called again with parts of the batch, to find the item at fault. It must be
> safe to repeat.

## Inputs

The signature says what one input is: the first argument of `run`, or, without `run`, an item of the
list in `forward`.

| Type of one input | What clients send | What the model gets |
|---|---|---|
| `ab.Image` | an uploaded file or base64 | RGB array `(height, width, 3)` of `uint8` |
| `str`, `list[float]`, … | JSON | the value, checked |
| a dataclass or pydantic model | a JSON object | an instance, checked |
| no annotation | anything | the value, unchecked |

An input that does not fit is answered with 400 and never reaches the model.

A long type is easier to read with a name:

```python
type Row = list[float]


class Total(ab.Model):
    task = "predict"

    @ab.batched(max_batch_size=256, max_wait_ms=0)
    def forward(self, rows: list[Row]) -> list[float]:
        return [sum(row) for row in rows]
```

### Your own input type

For a format that takes real work to decode, such as audio, write an `InputDecoder`. It runs in the
CPU pool, and the number of decoded inputs in memory is limited:

```python
import io
import wave
from typing import Annotated

import numpy as np


class WavDecoder(ab.InputDecoder):
    def decode(self, raw: object) -> object:
        if not isinstance(raw, bytes):
            raise ab.InvalidInputError("Upload a WAV file.")
        try:
            with wave.open(io.BytesIO(raw)) as audio:
                return np.frombuffer(audio.readframes(audio.getnframes()), dtype=np.int16)
        except (wave.Error, EOFError) as exc:
            raise ab.InvalidInputError("The file is not a WAV file.") from exc


type Audio = Annotated[np.ndarray, WavDecoder()]


class Loudness(ab.Model):
    task = "loudness"

    @ab.batched()
    def forward(self, clips: list[Audio]) -> list[float]:
        return [float(np.abs(clip.astype(np.float32)).mean()) for clip in clips]
```

## Request parameters

Declare the parameters in a class and add `run`, which handles one request:

```python
class SpamParams(ab.Params):
    min_score: float = 0.5


class SpamFilter(Spam):
    async def run(self, item: str, params: SpamParams) -> dict[str, object]:
        score = await self.forward(item)  # one item; joins a batch with other requests
        return {"is_spam": score >= params.min_score, "score": score}
```

```bash
curl localhost:8000/v1/classify -H "Content-Type: application/json" \
  -d '{"input": "Free money", "min_score": 0.7}'
```

`ab.Params` is a pydantic model: use `pydantic.Field` for limits and descriptions, which appear in
`/docs`. `run` always takes both arguments; a model without parameters writes `params: ab.Params`. Unknown
parameters are rejected. The names `model`, `input`, `file`, and
`background` are reserved.

## Several stages

`run` reads top to bottom, like code for one request. The stages it awaits are batched separately, so
the lines of different pages are recognized together:

```mermaid
flowchart LR
    page["page"] --> detect["detect<br/>batch of pages"]
    detect --> cut["offload(cut_out)<br/>CPU pool"]
    cut --> recognize["recognize.map<br/>batch of lines"]
    recognize --> text["text"]
```

```python hl_lines="24 25 26 27 28"
class OcrParams(ab.Params):
    min_length: int = 1


def width_bucket(line: str) -> int:
    return len(line) // 16


def cut_out(page: str, starts: list[int]) -> list[str]:
    return [page[start:].partition("/")[0] for start in starts]


class Ocr(ab.Model):
    task = "ocr"

    @ab.batched(max_batch_size=8)
    def detect(self, pages: list[str]) -> list[list[int]]:
        return [[0, *(i + 1 for i, char in enumerate(page) if char == "/")] for page in pages]

    @ab.batched(max_batch_size=64, key=width_bucket)
    def recognize(self, lines: list[str]) -> list[str]:
        return [line.upper() for line in lines]

    async def run(self, page: str, params: OcrParams) -> dict[str, object]:
        starts = await self.detect(page)
        lines = await self.offload(cut_out, page, starts)
        texts = await self.recognize.map(lines)
        return {"lines": [text for text in texts if len(text) >= params.min_length]}
```

This toy reads a string instead of an image; [examples/two_stages.py](https://github.com/vasilypht/anybatch/blob/main/examples/two_stages.py) is a
commented version of it.

| In `run` | |
|---|---|
| `await self.detect(item)` | Sends one item through a stage |
| `await self.recognize.map(items)` | Sends several items; results keep their order |
| `await self.offload(func, *args)` | Runs CPU work, such as cropping or NMS, in a thread pool |
| `self.count_tokens(n)` | Adds the tokens of this input to `usage` of the response |

> [!WARNING]
> `run` shares the event loop with all other requests. Move anything that computes for more than about a
> millisecond into a stage or into `offload`. The latter helps with code that releases the GIL, as NumPy,
> OpenCV, and Pillow do for large arrays.

`key` decides which items may share a batch. Use it when a batch must have one shape,
`key=lambda image: image.shape`, or to keep items of similar size together. It runs for every item, so
keep it cheap.

## Models on other servers

A model can call models that run on other anybatch servers. Clients then send a photo to one address, and
each model has as many replicas as it needs. This one finds objects and reads the text on each:

```bash
pip install "anybatch[remote]"
```

```python title="read_objects.py" hl_lines="8 9"
import anybatch as ab


class ReadObjects(ab.Model):
    task = "read-objects"

    def __init__(self, yolo: str, ocr: str) -> None:
        self.find = ab.remote.detect(yolo)
        self.read = ab.remote.ocr(ocr)

    async def run(self, photo: ab.ImageFile, params: ab.Params) -> list[str]:
        objects = (await self.find(photo, conf=0.4)).detections
        texts = await self.read.map(photo.crop(found.box) for found in objects)
        return [text.text for text in texts]
```

```bash
anybatch serve yolo11n.pt --port 8001
anybatch serve paddleocr --port 8002
anybatch serve read_objects.py --yolo http://localhost:8001 --ocr http://localhost:8002
curl localhost:8000/v1/read-objects -F file=@photo.jpg
```

The addresses are ordinary [options](#options), so they can also come from variables:
`ANYBATCH_MODEL_YOLO=http://yolo:8000`.

| | |
|---|---|
| `ab.remote.detect(url)`, `segment`, `ocr`, `classify`, `embeddings`, `ner`, `predict` | A model with a known task. Results have the types of [the client](python-client.md#methods) |
| `ab.remote.infer(url, "depth", result_type=Depth)` | A model with a task of its own |
| `await self.find(item, conf=0.4)` | Sends one input, with parameters of that model |
| `await self.read.map(items)` | Sends several at the same time; results keep their order |
| `photo.crop(box)` | Marks a part of an `ab.ImageFile` without cutting it out |

- Create remote models in `__init__` and keep them in attributes of `self`. They can be called in `run`, but
  not in `load`.
- Take the photo as `ab.ImageFile` rather than `ab.Image`: it keeps the original file, which is sent on
  unchanged. `photo.pixels` is the array.
- `map` sends parts of one photo as the file with [`regions`](http-api.md#request), so it travels and is
  decoded once. If the parts cover little of the photo, it cuts them out itself, which is then faster. The
  results are the same. The other server has to know `regions`, so upgrade it first.
- Up to 64 parts go in one request, and one replica handles them. Other inputs are requests of their own.
- `max_concurrency=64` is the most requests to a model at a time, `api_key` its key.
- `timings.remote_ms` in the response shows the wait for each model. If one is down, the answer is 503;
  if its queue is full, 429.

## Results

| `run` or `forward` returns | Entry in `data` |
|---|---|
| a dict, dataclass, or pydantic model | its fields, next to `index` and `object` |
| anything else | the value under `output` |

NumPy arrays and tensors become lists; NaN and infinity become `null`.

To reject an input, raise `ab.InvalidInputError("…")` anywhere in the model. Only the request that
caused it gets a 400 with your message. Any other exception is a 500 for the request, whose message
does not reveal details.

## Options

Arguments of `__init__` are options on the command line, converted by their annotations:

```python
class Detector(ab.Model):
    task = "detect"

    def __init__(self, weights: str, langs: list[str] | None = None, half: bool = False) -> None:
        self.weights = weights
        self.langs = langs or ["en"]
        self.half = half

    @ab.batched()
    def forward(self, images: list[ab.Image]) -> list[dict[str, object]]:
        return [{"weights": self.weights, "langs": self.langs, "half": self.half} for _ in images]
```

```bash
anybatch serve detector.py --weights best.pt --langs ru,en --half
```

Lists are separated by commas, `--half` means true, and `--no-half` means false. A missing or unknown
option is an error at startup.

The same options can come from variables, `ANYBATCH_MODEL_WEIGHTS=best.pt`, or from `options` in a
[YAML file](production.md#configuration).

If there are many options, or they need limits, declare them in a class. It is a pydantic model, so
limits, validators, and nested models work:

```python
from pathlib import Path

from pydantic import Field


class DetectorConfig(ab.Config):
    weights: Path
    langs: list[str] = ["en"]
    min_score: float = Field(default=0.3, ge=0, le=1)


class Detector(ab.Model):
    task = "detect"

    def __init__(self, config: DetectorConfig) -> None:
        self.config = config
```

Each field is an option: `--min-score 0.5` or `ANYBATCH_MODEL_MIN_SCORE=0.5`. `Config` is set once, when
the server starts; [`Params`](#request-parameters) come with every request.

## Serve it from Python

`ab.serve` starts the same server as `anybatch serve`:

```python
if __name__ == "__main__":
    ab.serve(Ocr, port=8000)
```

Pass the class: the server creates the model, with options from variables and YAML. `Ocr(...)` works
too, but keeps the options you gave it in code.

`ab.create_app` returns a FastAPI application instead. Run it with any ASGI server, such as
`uvicorn my_model:app`, add routes of your own, or mount it in an application you already have:

```python
from fastapi import FastAPI

app = ab.create_app(Ocr)

site = FastAPI(lifespan=app.router.lifespan_context)
site.mount("/ocr", app)  # POST /ocr/v1/ocr
```

> [!IMPORTANT]
> The lifespan loads the model. A mounted application does not get it by itself, and without it
> requests are answered with 503.

> [!TIP]
> Keep one worker process per GPU: each worker of the ASGI server loads its own copy of the model.

Arguments have the names of the [options](production.md#options) with underscores, such as
`max_pending=512` or `max_batch_size={"recognize": 64}`. They are defaults: YAML and variables
[override them](production.md#configuration). `create_app` does not take the host, the port, and the
settings of logging, which belong to your application.

## Use it without a server

The engine works without a server, for example in a script or a test:

```python
import asyncio


async def main() -> None:
    async with ab.Engine(Ocr(), max_pending=256, timeout_seconds=30) as engine:
        pages = ["milk/bread", "dear sir/regards"]
        results = await asyncio.gather(*(engine.infer(page, {"min_length": 5}) for page in pages))
    for result in results:
        print(result.output, result.stages["recognize"].largest_batch)


asyncio.run(main())
```

```text
{'lines': ['BREAD']} 4
{'lines': ['DEAR SIR', 'REGARDS']} 4
```

`largest_batch` is 4: the lines of both pages were read together.

| Error of `infer` | Meaning |
|---|---|
| `ab.InvalidInputError` | The input or a parameter is wrong |
| `ab.OverloadedError` | `max_pending` inputs are already in progress |
| `ab.RequestTimeoutError` | The request took longer than `timeout_seconds` |
| `ab.StageError` | A batched method failed; `__cause__` has the original error |
| `ab.EngineStoppedError` | The engine is not running |

All derive from `ab.AnyBatchError`.

If you want a type checker to check what you pass to `infer`, also write the types in brackets:
`class Ocr(ab.Model[str, OcrParams])`. They must agree with the signatures, or the model does not
start. Otherwise leave them out.

## Test it

`direct` calls a batched method with a ready batch, without an engine:

```python
model = Spam()
model.load()
assert model.forward.direct(["Free money", "Hello"]) == [2 / 3, 0.0]
```

Batching must not change results. Compare a batch with its items run one at a time, and with the
original library if there is one. Padding is the usual reason for a difference.
