# Getting started

## Install

anybatch needs Python 3.12 or newer. Install it from PyPI:

```bash
pip install anybatch
```

This is the core, which is enough for [your own models](writing-models.md). Each
[preset](presets.md) has an extra with the packages it needs:

```bash
pip install "anybatch[yolo]"
```

The extras are `yolo`, `easyocr`, `paddleocr`, `timm`, `embeddings`, `rerank`,
`transformers`, `speech`, `sklearn`, and `onnx`. Combine them with commas: `anybatch[yolo,sklearn]`.

<details markdown>
<summary>Your company only allows packages of a certain age</summary>

pip and uv choose older versions of the dependencies themselves: all of them have one that was released
by June 2026. The lowest versions are in
[`pyproject.toml`](https://github.com/vasilypht/anybatch/blob/main/pyproject.toml), and the tests pass on them.

</details>

<details markdown>
<summary>You want to work on anybatch itself or run the examples</summary>

Clone the repository and use [uv](https://docs.astral.sh/uv/). Commands then start with `uv run`:

```bash
git clone https://github.com/vasilypht/anybatch && cd anybatch
uv sync --all-extras --no-extra tensorrt
uv run anybatch --help
```

</details>

## Try a model in the terminal

`anybatch run` loads a model and answers right there, without a server. It takes the same models and
model options as `anybatch serve`:

```bash
anybatch run yolo11n.pt
```

```text
yolo11n · detect · takes images
Type a path, or drop a file here. /help shows the commands.
> photo.jpg
bus     0.94  [4, 229, 796, 728]
person  0.89  [671, 395, 810, 879]
101 ms
> /set conf=0.9
> photo.jpg
bus  0.94  [4, 229, 796, 728]
69 ms
> /save result.jpg
```

What to type depends on the model: paths, folders, and patterns such as `scans/*.png` for images, the
text itself for texts, JSON for everything else. A row may leave out its brackets: `5.1, 3.5, 1.4, 0.2`.
A line that starts with a space is always an input, also if a `/` follows.

| Command | |
|---|---|
| `/file PATH...` | Run files. For models that take texts or JSON |
| `/set NAME=VALUE...`, `/reset [NAME...]`, `/params` | Change, restore, and show the parameters of the model |
| `/json` | Show the last result in full |
| `/save PATH` | Save the last result |
| `/help`, `/exit` | Ctrl+D also leaves. Ctrl+C stops what is running |

With inputs on the command line, it prints the results and exits, with code 1 if an input failed. Files
come right after the model, before its options:

```bash
anybatch run yolo11n.pt photo.jpg --param conf=0.5
anybatch run yolo11n.pt photos/ -o results.jsonl
anybatch run embeddings texts.jsonl --weights intfloat/multilingual-e5-small -o vectors.jsonl
anybatch run embeddings --input "one text" --weights intfloat/multilingual-e5-small --json
```

The end of the path chooses the form of what `-o` and `/save` write. A file that exists is replaced,
but never an input:

| Path | |
|---|---|
| `results.jsonl` | One line per input: its entry of [`data`](http-api.md#response) with the path under `file`, or `error`. With `-o`, lines are written while the run goes on |
| `result.txt` | What the terminal shows, such as the recognized text |
| `result.jpg`, `.png`, `.webp` | The image with boxes and masks, for one input |
| `results/` | Such an image for each input, and `results.jsonl` |

For several inputs, `-o` shows a progress bar and errors instead of every result. `--json` prints the
lines of the JSONL file to stdout.

Files for models that take texts or JSON:

| File | |
|---|---|
| `.jsonl` | One input per line: the input itself, or an object with it under `input`. For texts, `text` works too |
| `.json` | What goes into `input` of a [request](http-api.md#request): one input or a list |
| `.txt` | One input |

## Serve a model

```bash
anybatch serve yolo11n.pt
```

ultralytics downloads the weights if they are missing. The server is ready once it logs
`model_loaded` and `Uvicorn running on http://127.0.0.1:8000`.

In a terminal, the server also shows its logo, version, and addresses. They go to stderr, and only if that
is a terminal, so they never mix with the logs on stdout.

Logs are written for people. Add `--log-format json` if a program collects them; see
[Logs](production.md#logs).

## Send a request

Upload a file. In a form, parameters of the model are ordinary fields. The
[Python client](https://vasilypht.github.io/anybatch/python-client/) sends the same request and returns typed results:

<div class="tabs" markdown>

```bash title="curl"
curl localhost:8000/v1/detect -F file=@photo.jpg -F conf=0.8
```

```python title="Python"
from anybatch_client import Client

with Client("http://localhost:8000") as client:
    for detection in client.detect("photo.jpg", conf=0.8).detections:
        print(detection.label, detection.score, detection.box)
```

</div>

The server answers with JSON:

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

## Try it in the browser

Open <http://localhost:8000/playground>, choose or paste an image, and move the thresholds. The page
draws boxes, masks, and text on the image and shows the JSON and the `curl` command behind it. It
works for [your own models](writing-models.md) too: items with a `box` or a `polygon` are drawn.

![The playground with the text of a receipt](images/playground.png)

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
input; for tables and other JSON, a `.json` file is what goes into `input`.

> [!WARNING]
> Anyone who can open the page can read these files, even if the server has API keys.

> [!TIP]
> <http://localhost:8000/docs> describes all endpoints and the parameters of the served model.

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

<div class="grid cards" markdown>

- **[Examples](examples.md)**

    Small tasks from start to finish.

- **[Presets](presets.md)**

    The options and responses of each ready-made model.

- **[Writing a model](writing-models.md)**

    From one method to several batched stages.

- **[Running in production](production.md)**

    What to set before opening a server to others.

</div>
