# PaddleOCR as an API

Read text in photos, scans, and PDF files over HTTP. The PP-OCR models run on ONNX Runtime, so
PaddlePaddle is not needed, and the English model comes with the package:

```bash
pip install "anybatch[paddleocr]" anybatch-client
anybatch serve paddleocr
```

For another language, name it: `--lang ru` reads Russian, Ukrainian, Belarusian, and English.
[All options](presets.md#paddleocr)

## Read a receipt

```bash
curl -O https://raw.githubusercontent.com/vasilypht/anybatch/main/examples/receipt.png
curl localhost:8000/v1/ocr -F file=@receipt.png
```

```python
from anybatch_client import Client

client = Client("http://localhost:8000")

receipt = client.ocr("receipt.png")
print(receipt.text)
for line in receipt.lines:
    print(line.score, line.text, line.polygon)
```

`text` has one line for each piece of text that was found. The name of an item and its price are two
pieces; `polygon` tells which of them are side by side.

## Read a PDF

The server takes images, so turn the pages into images first, here with `pip install pypdfium2 pillow`:

```python
import io

import pypdfium2


def pages(path: str) -> list[bytes]:
    images: list[bytes] = []
    for page in pypdfium2.PdfDocument(path):
        file = io.BytesIO()
        page.render(scale=2).to_pil().save(file, "PNG")  # 144 dots per inch
        images.append(file.getvalue())
    return images


for number, page in enumerate(client.ocr_many(pages("contract.pdf")), start=1):
    print(f"--- page {number}\n{page.text}")
```

A larger `scale` helps with small print. A long file is better sent as a job, as below:
`client.submit("ocr", pages("contract.pdf"))`.

## Read an archive of scans overnight

```bash
anybatch serve paddleocr --jobs-dir ./jobs
```

```python
from pathlib import Path

job = client.submit("ocr", sorted(Path("scans").glob("*.png")))
texts = [page.text if page else "unreadable" for page in job.wait().results]
```

Such a [background job](background-jobs.md) lets other requests go first and survives a restart of the
server. One request is limited to 64 MB, so split a large archive into several jobs.

## PaddleOCR or EasyOCR

`anybatch serve easyocr --langs ru,en` has the same endpoint and the same response, so you can try both
on your own pages without changing the client. EasyOCR runs on PyTorch and
[gains from batches](batching.md#on-a-gpu) on a GPU; PaddleOCR is faster without them, and that is its
default.
