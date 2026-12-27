# Serve a PyTorch model with batching

A network of your own needs a class with two methods: `load` reads the weights, and a batched method runs
them. This one names what is in a photo with ResNet-50 from torchvision, whose weights are downloaded at
the first start:

```bash
pip install anybatch anybatch-client torch torchvision
```

```python
# photos.py
import anybatch as ab
import numpy as np
import torch
from torchvision.models import ResNet50_Weights, resnet50


class Photos(ab.Model):
    task = "classify"

    def load(self) -> None:
        weights = ResNet50_Weights.DEFAULT
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = resnet50(weights=weights).eval().to(self.device)
        self.transform = weights.transforms()
        self.names = weights.meta["categories"]

    def prepare(self, image: np.ndarray) -> torch.Tensor:
        return self.transform(torch.from_numpy(image).permute(2, 0, 1))

    @ab.batched(max_batch_size=32, max_wait_ms=0)
    def forward(self, tensors: list[torch.Tensor]) -> list[tuple[float, int]]:
        with torch.inference_mode():
            logits = self.net(torch.stack(tensors).to(self.device))
            scores, classes = logits.softmax(dim=1).max(dim=1)
        return list(zip(scores.tolist(), classes.tolist()))

    async def run(self, image: ab.Image, params: ab.Params) -> dict[str, object]:
        tensor = await self.offload(self.prepare, image)
        score, index = await self.forward(tensor)
        return {"label": self.names[index], "label_id": index, "score": score}
```

```bash
anybatch serve photos.py
curl localhost:8000/v1/classify -F file=@photo.jpg
```

The entry of `data` in the answer:

```json
{"index": 0, "object": "classification", "label": "minibus", "label_id": 654, "score": 0.24948643147945404}
```

## What does what

- **`run`** handles one request and reads like code for one image. `ab.Image` says that clients upload
  images; the model gets an RGB array. `ab.Params` means that requests have no parameters; add
  [your own](writing-models.md#request-parameters) there.
- **`self.offload`** prepares the image in a pool of threads, so that the model does not wait for it.
- **`forward`** gets the tensors of all requests in flight. They have one shape here, so `torch.stack`
  works. If yours differ, group them: `@ab.batched(key=lambda tensor: tensor.shape)`.
- **`.tolist()`** once for the batch moves the results from the GPU in one step.

For weights of your own, change `load`:

```python
self.net = MyNetwork()
self.net.load_state_dict(torch.load("best.pth", map_location="cpu", weights_only=True))
self.net.eval().to(self.device)
```

`.eval()` matters: without it, batch normalization makes the answer to one client depend on the images of
the others.

## Check that batches change nothing

```python
import numpy as np

from photos import Photos

model = Photos()
model.load()
images = [np.random.default_rng(seed).integers(0, 256, (300, 400, 3), np.uint8) for seed in range(8)]
tensors = [model.prepare(image) for image in images]

together = model.forward.direct(tensors)
alone = [model.forward.direct([tensor])[0] for tensor in tensors]
assert [index for _, index in together] == [index for _, index in alone]
assert np.allclose([score for score, _ in together], [score for score, _ in alone], atol=1e-3)
```

## Measure it

With the server running, 32 clients at once show whether batches form and what they give:

```bash
anybatch bench photo.jpg --concurrency 1,32
```

[Batching and tuning](batching.md#measure-first) explains the numbers. [Writing a model](writing-models.md)
goes on from here: parameters of a request, options, and models of several steps.
