# Pipelines of several models

Find price tags on a photo and read each of them; find faces and classify them: such a flow takes two models.
With anybatch each has a server of its own, and one more server connects them. Clients send a photo to one
address and know nothing about the models behind it:

```mermaid
flowchart LR
    a["worker 1"] --> p["read-objects"]
    b["worker 2"] --> p
    c["worker 3"] --> p
    p --> y["YOLO"]
    p --> o1["OCR, copy 1"]
    p --> o2["OCR, copy 2"]
```

The server in the middle needs no GPU and no PyTorch:

```bash
pip install "anybatch[remote]"
```

If the models are small and always used together, one model with
[several stages](writing-models.md#several-stages) is simpler. For a script that you run once,
[the client](python-client.md) is enough.

## Connect the models

```python title="read_objects.py" hl_lines="17 18 22"
from pydantic import Field

import anybatch as ab


class ReadParams(ab.Params):
    conf: float = Field(default=0.25, ge=0, le=1)
    min_score: float = Field(default=0.5, ge=0, le=1)


class ReadObjects(ab.Model):
    """Finds objects on a photo and reads the text on each."""

    task = "read-objects"

    def __init__(self, yolo: str, ocr: str) -> None:
        self.find = ab.remote.detect(yolo)
        self.read = ab.remote.ocr(ocr)

    async def run(self, photo: ab.ImageFile, params: ReadParams) -> list[str]:
        objects = (await self.find(photo, conf=params.conf)).detections
        crops = [photo.crop(found.box) for found in objects]
        texts = await self.read.map(crops, min_score=params.min_score)
        return [text.text for text in texts]
```

Start the models, and then the pipeline with their addresses:

```bash
anybatch serve yolo11n.pt --port 8001
anybatch serve paddleocr --port 8002
anybatch serve read_objects.py --yolo http://localhost:8001 --ocr http://localhost:8002
```

```bash
curl localhost:8000/v1/read-objects -F file=@photo.jpg
```

Branches and loops are ordinary `if` and `for` in `run`. The addresses are [options](writing-models.md#options)
of the model, so they can also come from variables, `ANYBATCH_MODEL_YOLO=http://yolo:8000`, or from YAML.

## Call it from many workers

Workers of a queue, web servers, and scripts all call the same address:

```python title="worker.py"
from anybatch_client import Client

client = Client("http://localhost:8000")


def handle(photo: bytes) -> list[str]:
    return client.infer("read-objects", photo).output
```

- Photos of different workers are handled at the same time, and YOLO and OCR put them into common batches.
- The server takes 256 inputs at a time, see [`--max-pending`](production.md#options), and answers the
  others with 429. The client repeats a request up to 2 times and then raises `OverloadedError`: return the
  task to the queue.
- In an `async` program, use `AsyncClient` with the same methods.

## Parameters for one caller

**In a request.** What `ReadParams` declares can differ in each request. Requests with different values still
share batches:

```python
client.infer("read-objects", photo)
client.infer("read-objects", photo, conf=0.6, min_score=0.8)  # stricter
```

**At the start.** Weights, `--half`, and `--imgsz` of YOLO belong to a server. If some callers need others, start
one more server and choose between them in `run`:

```bash
anybatch serve yolo11n.pt --imgsz 1280 --port 8003
```

```python title="read_large.py"
import anybatch as ab


class ReadParams(ab.Params):
    large: bool = False


class ReadObjects(ab.Model):
    task = "read-objects"

    def __init__(self, yolo: str, yolo_large: str, ocr: str) -> None:
        self.find = ab.remote.detect(yolo)
        self.find_large = ab.remote.detect(yolo_large)
        self.read = ab.remote.ocr(ocr)

    async def run(self, photo: ab.ImageFile, params: ReadParams) -> list[str]:
        find = self.find_large if params.large else self.find
        objects = (await find(photo)).detections
        texts = await self.read.map(photo.crop(found.box) for found in objects)
        return [text.text for text in texts]
```

Both copies of the model take memory of the GPU.

## Scale one model

`timings.remote_ms` in the response shows how long the pipeline waited for each model:
`{"find": 48.2, "read": 395.7}`. If it grows for `read` under load, OCR is the one to scale. Start more copies
of it and put a load balancer in front of them:

```nginx title="nginx.conf"
events {}

http {
    upstream ocr {
        least_conn;
        server localhost:8011;
        server localhost:8012;
    }

    server {
        listen 8002;
        client_max_body_size 64m;  # 1 MB by default, too little for photos

        location / {
            proxy_pass http://ocr;
        }
    }
}
```

The pipeline gets the address of the load balancer, `--ocr http://localhost:8002`; nothing else changes. Copies
help with many photos, not with a single one: up to 64 parts of a photo go to one copy.

**Capacity of its own.** To keep a nightly archive from slowing down live requests, start the same file once
more with another OCR server, and give its address to the workers of the archive:

```bash
anybatch serve read_objects.py --yolo http://localhost:8001 --ocr http://localhost:8004 --port 8005
```

## Run it inside your application

The same class runs without a server of its own, in any `asyncio` program. In FastAPI:

```python title="app.py"
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile
from read_objects import ReadObjects

import anybatch as ab

engine = ab.Engine(ReadObjects(yolo="http://localhost:8001", ocr="http://localhost:8002"))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    async with engine:  # opens the connections, and closes them at the end
        yield


app = FastAPI(lifespan=lifespan)


@app.post("/shop/prices")
async def prices(photo: UploadFile) -> list[str]:
    result = await engine.infer(await photo.read(), {"conf": 0.4})
    return result.output
```

Paths, authorization, and the shape of the answer are then yours. [`ab.create_app`](writing-models.md#serve-it-from-python)
is in between: the API of anybatch, to which you add paths.

## Reference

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
- `max_concurrency=64` is the most requests to a model at a time, `api_key` its key.
- If a model is down, the answer is 503; if its queue is full, 429.
