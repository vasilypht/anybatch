# Getting started

## Install

anybatch needs Python 3.12 or newer. It is not on PyPI yet, so install it from GitHub:

```bash
pip install "anybatch @ git+https://github.com/vasilypht/anybatch"
```

This is the core, which is enough for [your own models](writing-models.md). Each
[preset](presets.md) has an extra with the packages it needs:

```bash
pip install "anybatch[yolo] @ git+https://github.com/vasilypht/anybatch"
```

The extras are `yolo`, `easyocr`, `paddleocr`, `timm`, `embeddings`, `transformers`, `sklearn`,
and `onnx`. Combine them with commas: `anybatch[yolo,sklearn]`.

To work on anybatch itself or run the examples, clone the repository and use
[uv](https://docs.astral.sh/uv/). Commands then start with `uv run`:

```bash
git clone https://github.com/vasilypht/anybatch && cd anybatch
uv sync --all-extras
uv run anybatch --help
```

## Serve a model

```bash
anybatch serve yolo11n.pt
```

ultralytics downloads the weights if they are missing. The server is ready once it logs
`model_loaded` and `Uvicorn running on http://127.0.0.1:8000`.

Add `--log-format console` for logs that are easier to read in a terminal.

## Send a request

Upload a file. Parameters of the model are ordinary form fields:

```bash
curl localhost:8000/v1/detect -F file=@photo.jpg -F conf=0.8
```

```json
{
  "id": "detect-34ae7e2b0cab4699918f9df537c2c7cf",
  "object": "list",
  "created": 1798198709,
  "model": "yolo11n",
  "data": [
    {
      "index": 0,
      "object": "detection",
      "width": 810,
      "height": 1080,
      "detections": [
        {"label": "bus", "label_id": 5, "score": 0.9402, "box": [3.83, 229.36, 796.19, 728.41]},
        {"label": "person", "label_id": 0, "score": 0.8882, "box": [671.02, 394.83, 809.81, 878.71]}
      ]
    }
  ],
  "usage": {"inputs": 1},
  "timings": {"decode_ms": 53.58, "queue_ms": 5.49, "infer_ms": 142.65, "total_ms": 212.07}
}
```

Two more people were found in this photo; they are left out here.

The [Python client](../client/README.md) sends the same request and returns typed results:

```python
from anybatch_client import Client

with Client("http://localhost:8000") as client:
    for detection in client.detect("photo.jpg", conf=0.8).detections:
        print(detection.label, detection.score, detection.box)
```

## Try it in the browser

Open <http://localhost:8000/playground>, choose or paste an image, and move the thresholds. The page
draws boxes, masks, and text on the image and shows the JSON and the `curl` command behind it. It
works for [your own models](writing-models.md) too: items with a `box` or a `polygon` are drawn.

- **Compare** runs the model twice and shows both results side by side, such as
  `conf=0.25` and `conf=0.5`.
- **Classes, labels, masks, and zoom** are switched above and beside the image. Zoom with the buttons
  or with Ctrl and the wheel, and drag to move. *Download image* saves what you see in full size.
- **curl** and **Python** show the request as code to paste. The key is read from `ANYBATCH_API_KEY`.
- **Copy link** gives an address with the current parameters. The input and the key are not in it.

### Examples on the page

Let visitors try the model without a file of their own:

```bash
anybatch serve yolo11n.pt --playground-examples samples/
```

Every file in the directory, up to 50, becomes a button. For models that take text, a `.txt` file is one
input; for tables and other JSON, a `.json` file is what goes into `input`. Anyone who can open the
page can read these files, even if the server has API keys.

<http://localhost:8000/docs> describes all endpoints and the parameters of the served model.

## Try it without weights

The repository has a toy OCR model that needs nothing but the core. A page is a string whose lines
are separated by `/`:

```bash
uv run anybatch serve examples/two_stages.py
```

```bash
curl localhost:8000/v1/ocr -H "Content-Type: application/json" \
  -d '{"input": "milk/bread/total 12.50", "min_length": 5}'
```

## Next steps

- [Presets](presets.md): the options and responses of each ready-made model.
- [Writing a model](writing-models.md): from one method to several batched stages.
- [Running in production](production.md): what to set before opening a server to others.
