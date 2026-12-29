# Serve YOLO as an API

From a `.pt` file to an HTTP API that answers many clients in batches.

```bash
pip install "anybatch[yolo]" anybatch-client
anybatch serve yolo11n.pt
```

Give it your own `best.pt` in the same way. Detection, segmentation, and classification work; the
weights decide which one it is.

> [!IMPORTANT]
> The `yolo` extra installs ultralytics under AGPL-3.0. Whoever serves YOLO models has to comply with
> that license or buy a commercial one.

## Count people in a photo

```bash
curl localhost:8000/v1/detect -F file=@street.jpg -F conf=0.5
```

```python
from anybatch_client import Client

client = Client("http://localhost:8000")

photo = client.detect("street.jpg", conf=0.5)
print(sum(item.label == "person" for item in photo.detections))  # 4
```

To get only people from the server, send `classes=[0]`. [All parameters](presets.md#detection)

## Go through a folder

Requests sent at the same time share batches, so send several at once:

```python
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

paths = sorted(Path("photos").glob("*.jpg"))
with ThreadPoolExecutor(16) as pool:
    for path, photo in zip(paths, pool.map(client.detect, paths)):
        print(path.name, [item.label for item in photo.detections])
```

## Find objects in a video

Read the frames with OpenCV and send 16 in each request. OpenCV comes with the `yolo` extra; on a machine
that has only the client, run `pip install opencv-python-headless`:

```python
from collections.abc import Iterator
from itertools import batched

import cv2


def frames(path: str) -> Iterator[bytes]:
    video = cv2.VideoCapture(path)
    while True:
        found, frame = video.read()
        if not found:
            return
        yield cv2.imencode(".jpg", frame)[1].tobytes()


number = 0
for chunk in batched(frames("street.mp4"), 16):
    for frame in client.detect_many(chunk, conf=0.5):
        print(number, [item.label for item in frame.detections])
        number += 1
```

Each frame is handled on its own: anybatch does not track objects from one frame to the next.

## Make it faster

- On a GPU, 32 clients got [2.2 times more answers](batching.md#on-a-gpu) from `yolo11n.pt` than when ultralytics was
  called for each request, and 5.7 times more with `--half --tensorrt`. On a CPU, batches of YOLO bring next to nothing.
- On an NVIDIA GPU, start small models for detection and segmentation with both options:

  ```bash
  anybatch serve yolo11n.pt --half --cuda-graphs
  ```

  `--half` uses 16-bit floats. `--cuda-graphs` gave [1.3 to 2 times more answers](batching.md#cuda-graphs-of-yolo) for
  `yolo11n.pt` with the same boxes, for about 1.2 GB of the GPU's memory and 3 more seconds at the start. The network of
  `yolo11m.pt` gained nothing from it, so leave it out for models from `m` up.
- For models from `m` up, NVIDIA's TensorRT gave [1.4 to 1.8 times more answers](batching.md#tensorrt-for-yolo) with
  `yolo11m.pt`:

  ```bash
  pip install "anybatch[yolo,tensorrt]"
  anybatch serve yolo11m.pt --half --tensorrt
  ```

  The packages take another 3.8 GB to download, and the first start about 20 seconds more. Small models are as fast
  with `--cuda-graphs`.
- `anybatch tune yolo11n.pt photos/*.jpg --clients 32` [tries the options](batching.md#tuning) on your
  machine.

## Next

Images with YOLO for the CPU and for GPUs are on [Docker Hub](docker.md). Before others use the server, read
[Running in production](production.md).
