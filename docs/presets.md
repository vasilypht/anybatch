# Presets

A preset is a ready-made model. It returns what the library it is built on returns; the
[integration tests](https://github.com/vasilypht/anybatch/tree/main/tests/integration) compare the two, with several requests in a batch.

| Preset | Serve | Endpoint |
|---|---|---|
| [`yolo`](#yolo) | `anybatch serve yolo11n.pt` | `/v1/detect`, `/v1/segment`, or `/v1/classify` |
| [`easyocr`](#easyocr) | `anybatch serve easyocr --langs ru,en` | `/v1/ocr` |
| [`paddleocr`](#paddleocr) | `anybatch serve paddleocr --lang ru` | `/v1/ocr` |
| [`timm`](#timm) | `anybatch serve timm --weights resnet50.a1_in1k` | `/v1/classify` |
| [`embeddings`](#embeddings) | `anybatch serve embeddings --weights intfloat/multilingual-e5-small` | `/v1/embeddings` |
| [`rerank`](#rerank) | `anybatch serve rerank --weights BAAI/bge-reranker-v2-m3` | `/v1/rerank` |
| [`transformers`](#transformers) | `anybatch serve transformers --weights dslim/bert-base-NER` | `/v1/classify` or `/v1/ner` |
| [`speech`](#speech) | `anybatch serve speech` | `/v1/transcribe` |
| [`sklearn`](#scikit-learn) | `anybatch serve model.joblib` | `/v1/classify` or `/v1/predict` |
| [`onnx`](#onnx) | `anybatch serve model.onnx` | those of `yolo` for YOLO, else `/v1/predict` |

Every preset is installed with [an extra of the same name](getting-started.md#install). The options
below come on top of [those of the server](production.md#options). Responses show one entry of
`data`; [the rest of the response](http-api.md#response) is the same for all models.

`--device` is `auto` by default: the first GPU, or the CPU without one. Asking for a GPU that does
not exist, such as `cuda:1`, is an error.

> [!NOTE]
> On a GPU, all presets for images and texts have been [measured](batching.md#on-a-gpu). The results of
> `embeddings`, `rerank`, `transformers`, `timm`, `yolo`, also as an ONNX file, and `speech` with GigaAM v4
> have been compared with the libraries there. `paddleocr` has been compared with its own results on a CPU, for English only.
> The results of `easyocr` have been checked only on a CPU.

## Which preset serves a file

Give a file or a folder instead of a preset, and anybatch looks inside to choose one:

```bash
anybatch serve best.pt
anybatch serve ./my-bert
```

| What it finds | Preset |
|---|---|
| A `.pt` file with a model of ultralytics | `yolo` |
| A pickle or joblib file with a model of scikit-learn, XGBoost, LightGBM, or CatBoost; any other pickle named `.joblib`, `.pkl`, or `.pickle` | `sklearn` |
| A file named `.onnx` | `onnx` |
| A folder with a reranker: a text classifier with a single score, or a language model saved as a `CrossEncoder` | `rerank` |
| A folder whose `config.json` names a text classifier or a model for entities | `transformers` |
| Any other folder saved by sentence-transformers | `embeddings` |
| A folder saved by timm for Hugging Face | `timm` |

The server logs `preset_chosen` with the preset and the reason.

> [!WARNING]
> Choosing runs no code from the file, but serving a `.pt` or a pickle does. Serve only files you trust.

If the contents do not settle it, the server does not guess: it stops, says what it found, and asks for a
preset. That happens most often with a PyTorch file that holds only weights, because it does not say which
network they belong to.

A preset you name yourself always wins, whatever the file looks like:

```bash
anybatch serve yolo --weights best.pt
anybatch serve transformers --weights ./my-bert
```

Name it also for weights on Hugging Face, such as `--weights dslim/bert-base-NER`. A missing `.pt` file is
taken for YOLO, so that ultralytics can download `yolo11n.pt`.

## Decoding of images

JPEG files are decoded with OpenCV, which comes with `yolo`, `easyocr`, and `paddleocr`.
Without it, Pillow decodes the same pixels more slowly, and the server logs `opencv_not_available` at
startup. Install `opencv-python-headless` to fix that.

### Large photos

A photo of 12 megapixels takes longer to decode than a small network takes to look at it, and most of its
pixels are thrown away: YOLO sees 640 of them on the longer side. With `--fast-decode`, the presets `yolo`,
`timm`, and `paddleocr` decode a JPEG file 2, 4, or 8 times smaller at once:

```bash
anybatch serve yolo11n.pt --fast-decode
```

By default, YOLO and the classifiers keep at least twice as many pixels per side as the network takes, and
PaddleOCR as many as it uses itself, 2000. Photos too small for that are decoded as before, and so are other
formats. Boxes still refer to the original photo. [`--decode-margin`](#choosing-the-size) changes how much is kept.

| | Photo of 4000x3000 is decoded at | Decoding, one CPU core | Results |
|---|---|---|---|
| `yolo`, detection and segmentation | 2000x1500 | 58 ms instead of 97 | On 128 photos, mAP50-95 of `yolo11n.pt` is 0.484 instead of 0.481, and of `yolo11m.pt` 0.619 instead of 0.618; 593 of 641 and 709 of 766 boxes are nearly the same |
| `timm`, `yolo` for classification | 1000x750 | 52 ms instead of 97, and resizing 8 ms instead of 76 | `resnet50` on 96 photos: the same class for 92 |
| `paddleocr` | 2000x1500 | 58 ms instead of 97 | 30 drawn pages with letters of 24 to 48 pixels: mistakes in 1 line of 360 instead of 19 |

The photos were small ones from COCO, enlarged and with noise added. Measured on a CPU; scans
and phone photos of real pages have not been tried. The option is off by default, because
the results differ a little from those of the libraries, which shrink the full photo and get other pixels.
Turn it on if your photos are large and the CPU cores are busy.

Requests per second with such photos on an RTX 5060 Ti with 16 CPU cores, `--half` for YOLO and timm:

| | 1 client | 8 clients | 32 clients | 64 clients |
|---|---|---|---|---|
| `yolo11n.pt` | 22 → 36 | 107 → 182 | 118 → 221 | 112 → 239 |
| `yolo11m.pt` | 22 → 36 | 102 → 165 | 110 → 189 | 102 → 219 |
| `resnet50` from timm | 11 → 38 | 72 → 207 | 85 → 274 | 82 → 272 |
| `paddleocr`, pages of 12 lines | 7.0 → 8.6 | 11.6 → 12.2 | not reliable | not measured |

PaddleOCR gains little, because reading the lines takes most of its time.

#### Choosing the size

`--decode-margin` says how many times more pixels per side to keep than the network takes: less is faster, more is
closer to the results without the option. A JPEG file can be decoded only 2, 4, or 8 times smaller, and the server
takes the smallest of these sizes that leaves enough. For YOLO with `--imgsz 640`:

| `--decode-margin` | 4000x3000 | 1920x1440 |
|---|---|---|
| 0.5 | 500x375 | 480x360 |
| 1 | 1000x750 | 960x720 |
| 1.5 | 1000x750 | 960x720 |
| 2, the default | 2000x1500 | full size |
| 4 | full size | full size |

So for photos that are only somewhat large, try 1.5. If some are much larger, it applies to them too: 4000x3000 is
then decoded at 1000x750, as with 1:

```bash
anybatch serve yolo11n.pt --fast-decode --decode-margin 1.5
```

Check the results on your own photos. On 128 photos, mAP50 changed like this:

| | Photos | Without the option | With it |
|---|---|---|---|
| `yolo11m.pt`, margin 1 | 12 megapixels | 0.784 | 0.770 |
| `yolo11m.pt`, margin 2 | 12 megapixels | 0.784 | 0.784 |
| `yolo11m.pt`, margin 1.5 | 1920x1440 | 0.778 | 0.773 |
| `yolo11n.pt`, margin 1.5 | 1920x1440 | 0.646 | 0.656 |
| `yolo11n.pt`, margin 0.5 | 12 megapixels | 0.657 | 0.653 |

Smaller photos also gain less: decoding 1920x1440 took about 10 ms instead of 13 to 16 on one CPU core. A margin
below 1 gives the network fewer pixels than it takes, so small objects and letters may get lost.

`easyocr` does not have the option: it reads the lines at the full size of the page, so small letters would
suffer.

## YOLO

Detection, instance segmentation, and classification with `.pt` weights of
[ultralytics](https://github.com/ultralytics/ultralytics); for exported files see [ONNX](#onnx). The weights decide the task and with it
the endpoint. Other tasks, such as pose, are rejected at startup.

> [!IMPORTANT]
> ultralytics is licensed under AGPL-3.0. Whoever serves YOLO models has to comply with that license
> or buy a commercial one.

| Option | Default | |
|---|---|---|
| `--weights` | from the file name | A `.pt` file, or a name ultralytics can download |
| `--device` | `auto` | PyTorch device |
| `--imgsz` | 640; 224 for classification | Longer side of the image given to the network |
| `--half` | off | 16-bit floats, meant for GPUs |
| `--cuda-graphs` | off | Record [CUDA graphs](batching.md#cuda-graphs-of-yolo), for detection and segmentation on an NVIDIA GPU |
| `--tensorrt` | off | Run the network on [TensorRT](batching.md#tensorrt-for-yolo) instead of PyTorch, for detection and segmentation on an NVIDIA GPU |
| `--fast-decode` | off | Decode [large JPEG files](#large-photos) at a reduced size |
| `--decode-margin` | 2 | With `--fast-decode`, [how many pixels to keep](#choosing-the-size) |

### Detection

| Parameter | Default | |
|---|---|---|
| `conf` | 0.25 | Lowest score to return |
| `iou` | 0.7 | Boxes of one class that overlap more than this are merged. No effect on models without NMS, such as YOLO26 |
| `max_det` | 300 | Most detections per image, up to 3000 |
| `classes` | all | Return only these class ids |

<div class="tabs" markdown>

```bash title="curl"
curl localhost:8000/v1/detect -F file=@photo.jpg -F 'classes=[0,5]'
```

```python title="Python"
client.detect("photo.jpg", classes=[0, 5]).detections
```

</div>

In a form, write `classes` as a JSON list, also for a single class: `classes=[5]`.

```json
{
  "index": 0, "object": "detection", "width": 810, "height": 1080,
  "detections": [
    {"label": "bus", "label_id": 5, "score": 0.9402, "box": [3.83, 229.36, 796.19, 728.41]}
  ]
}
```

`box` is `[x1, y1, x2, y2]` in pixels of the original image, after its EXIF rotation.

### Segmentation

Takes the parameters of detection and `mask_format`. Each detection also has a `mask`:

| `mask_format` | `mask` | |
|---|---|---|
| `polygon` (default) | `{"format": "polygon", "points": [[[x, y], …], …]}` | One polygon per visible part. Compact and approximate: holes are filled |
| `rle` | `{"format": "rle", "size": [height, width], "counts": […]}` | Exact. COCO's uncompressed run-length encoding, by columns |

### Classification

Takes `top_k`, 5 by default, and returns the best class with the runners-up under `top`:

```json
{
  "index": 0, "object": "classification", "label": "minibus", "label_id": 654, "score": 0.571,
  "top": [
    {"label": "minibus", "label_id": 654, "score": 0.571},
    {"label": "police_van", "label_id": 734, "score": 0.3375}
  ]
}
```

## EasyOCR

Finds the lines of a page and reads them. Lines of all pages in flight are read together.

On a CPU, EasyOCR by default reads with 8-bit numbers, and the score of a line would then depend on the
lines read with it. anybatch uses 32-bit floats, so scores equal those of
`easyocr.Reader(..., quantize=False)` and can differ from its default ones.

| Option | Default | |
|---|---|---|
| `--langs` | `en` | [Language codes of EasyOCR](https://www.jaided.ai/easyocr/), such as `ru,en` |
| `--device` | `auto` | PyTorch device |
| `--model-dir` | `~/.EasyOCR` | Folder with the weights; missing ones are downloaded |
| `--canvas-size` | 2560 | Pages with a longer side are shrunk to this for finding lines |
| `--half` | off | 16-bit floats; on a GPU [1.2 to 1.9 times more pages per second](batching.md#easyocr-with-16-bit-floats) |

| Parameter | Default | |
|---|---|---|
| `min_score` | 0 | Lowest score of a line to return |
| `text_threshold` | 0.7 | How sure the detector must be that a region is text |
| `low_text` | 0.4 | Lower values give larger boxes |
| `link_threshold` | 0.4 | Confidence needed to join characters into one line |

An entry of `data` has the whole `text` and its `lines` from top to bottom. `polygon` holds the four
corners of a line, clockwise from the top left:

```json
{
  "index": 0, "object": "ocr", "text": "TOTAL 12.50",
  "lines": [
    {"text": "TOTAL 12.50", "score": 0.8563791984381555, "polygon": [[37, 63], [281, 63], [281, 107], [37, 107]]}
  ]
}
```

## PaddleOCR

Finds and reads the lines of a page with the PP-OCR models, and turns lines that are upside down. They
run on ONNX Runtime through [RapidOCR](https://github.com/RapidAI/RapidOCR), without PaddlePaddle.

| Option | Default | |
|---|---|---|
| `--lang` | `en` | One language, such as `en`, `de`, `ch`, or `ru` |
| `--size` | `small` | `tiny`, `small`, or `medium`. Russian has one recognizer, so there it only concerns finding lines |
| `--device` | `auto` | `cpu`, `cuda`, or `cuda:1`; a GPU needs [another package](#onnx) |
| `--model-dir` | that of `rapidocr`, or `~/.cache/anybatch/paddleocr` if that is read-only, as in [Docker](docker.md) | Folder with the weights; missing ones are downloaded from ModelScope |
| `--fast-decode` | off | Decode [large JPEG files](#large-photos) at a reduced size |
| `--decode-margin` | 1 | With `--fast-decode`, [how many pixels to keep](#choosing-the-size) |

One model reads a group of languages: `--lang ru` knows Russian, Ukrainian, Belarusian, and English. The
small model for English, Chinese, and most European languages with the Latin alphabet comes with the
package.

| Parameter | Default | |
|---|---|---|
| `min_score` | 0.5 | Lowest score of a line to return |
| `box_thresh` | 0.5 | How sure the detector must be that a region is text |
| `unclip_ratio` | 1.6 | Larger values, up to 5, give larger boxes |

The response is that of [EasyOCR](#easyocr).

RapidOCR pads each line to the widest of its neighbors; anybatch pads to a width that does not depend on
them. So scores can differ by a few hundredths, and an unclear line can get another character or space,
as it does in RapidOCR itself when its batch size changes.

> [!WARNING]
> RapidOCR before version 3.10 often misses that a long line is upside down, and then reads nonsense.

## timm

Image classifiers from [timm](https://github.com/huggingface/pytorch-image-models), with the
preprocessing timm keeps for the weights.

| Option | Default | |
|---|---|---|
| `--weights` | required | A name in timm, such as `resnet50.a1_in1k`, `hf-hub:user/model`, or `local-dir:path` for a folder |
| `--checkpoint` | none | File with fine-tuned weights; `--weights` then only names the architecture |
| `--labels` | from the weights | Class names, `cat,dog`, or a `.txt` file with one per line. Required with `--checkpoint` |
| `--device` | `auto` | PyTorch device |
| `--half` | off | 16-bit floats, meant for GPUs |
| `--fast-decode` | off | Decode [large JPEG files](#large-photos) at a reduced size |
| `--decode-margin` | 2 | With `--fast-decode`, [how many pixels to keep](#choosing-the-size) |

```bash
anybatch serve timm --weights resnet50 --checkpoint best.pth --labels cat,dog
```

The parameter `top_k` and the response are those of [YOLO classification](#classification).

## Embeddings

Turns texts into vectors with BERT, E5, BGE, or any other text transformer that
[sentence-transformers](https://github.com/huggingface/sentence-transformers) loads. Pooling,
normalization, and prompts come with the weights.

| Option | Default | |
|---|---|---|
| `--weights` | required | A name on Hugging Face, or a folder |
| `--device` | `auto` | PyTorch device |
| `--half` | off | 16-bit floats, meant for GPUs |
| `--compile` | off | Compile the network with `torch.compile`; [for small models on an NVIDIA GPU](batching.md#compiled-networks) |
| `--no-packing` | | Pad batches, as without an NVIDIA GPU or `--half`; see [batches without padding](batching.md#batches-without-padding) |
| `--prompts` | those of the weights | More [prompts](#prompts) by name, as JSON: `'{"query": "query: "}'` |

| Parameter | Default | |
|---|---|---|
| `dimensions` | all | Return only this many first numbers, scaled to length 1. For models trained for it |
| `encoding_format` | `float` | `base64` returns little-endian 32-bit floats as one string |
| `prompt` | none | Your own text to put before the input. An empty string turns off the default prompt of the model |
| `prompt_name` | that of the model | Name of a [prompt](#prompts) to put before the text, such as `query`. Not together with `prompt` |
| `truncate` | `false` | Cut a text over the limit of the model instead of answering 400 |

```json
{"index": 0, "object": "embedding", "embedding": [0.0402, -0.0291, 0.0517]}
```

Clients of OpenAI's embeddings API work too. They send texts; arrays of token ids are not accepted:

```python
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
client.embeddings.create(model="embeddings", input=["first text", "second text"])
```

### Prompts

Many models are trained to see a short prompt before the text, often one for questions and another, or
none, for documents.

> [!IMPORTANT]
> Without its prompt the search gets worse, and no error tells you. The card of the model says which
> prompts it needs.

**The weights declare them**, as those of Qwen3-Embedding do. Choose one by name:

```python
client.embeddings("how do I return an order?", prompt_name="query")
client.embeddings("Returns are accepted within 14 days")  # Qwen3 takes documents without a prompt
```

**The weights do not declare them**, as with E5. Name them when you start the server:

```bash
anybatch serve embeddings --weights intfloat/multilingual-e5-small \
  --prompts '{"query": "query: ", "passage": "passage: "}'
```

```python
client.embeddings("how do I return an order?", prompt_name="query")
client.embeddings("Returns are accepted within 14 days", prompt_name="passage")
```

> [!NOTE]
> sentence-transformers gives every model the names `query` and `document`, with empty texts if the
> weights say nothing else. So without `--prompts`, `prompt_name="query"` changes nothing for E5. Any other
> unknown name is answered with 400 and the list of known ones.

**The prompt depends on the request.** Send it as `prompt`. Qwen3-Embedding, for example, takes a
description of the task:

```python
task = "Instruct: Find the support article that answers the question\nQuery:"
client.embeddings("how do I return an order?", prompt=task)
```

The prompt counts toward the limit of tokens and `usage`. OpenAI's client sends both parameters in
`extra_body={"prompt_name": "query"}`.

## Rerank

```bash
anybatch serve rerank --weights BAAI/bge-reranker-v2-m3
```

Orders documents by relevance to a query, usually the 20 to 100 that a search by `embeddings` has found.
Serves cross-encoders that sentence-transformers can load: BGE, `cross-encoder/ms-marco-*`, and language
models such as `Qwen/Qwen3-Reranker-0.6B`. Models that need code of their own (`trust_remote_code`) are
not supported.

The request is the one of Cohere, Jina, and vLLM, so their clients work with it, such as `Client` of the
`cohere` package or LiteLLM with the provider `jina_ai`. `ClientV2` of `cohere` does not: it calls `/v2/rerank`.

<div class="tabs" markdown>

```bash title="curl"
curl localhost:8000/v1/rerank -H "Content-Type: application/json" -d '{
  "query": "What is the capital of France?",
  "documents": ["Berlin is the capital of Germany.", "Paris is the capital of France."],
  "top_n": 1
}'
```

```python title="Python"
documents = ["Berlin is the capital of Germany.", "Paris is the capital of France."]
client.rerank("What is the capital of France?", documents, top_n=1).results
```

</div>

```json
{
  "id": "rerank-…", "object": "list", "created": 1798282965, "model": "rerank",
  "results": [{"index": 1, "relevance_score": 0.9998}],
  "usage": {"inputs": 1, "prompt_tokens": 36, "total_tokens": 36},
  "timings": {"decode_ms": 0.0, "queue_ms": 0.41, "infer_ms": 71.6, "total_ms": 73.2}
}
```

`index` is the position of the document in the request.

> [!IMPORTANT]
> The scale of `relevance_score` is that of the model: BGE gives 0 to 1, while `cross-encoder/ms-marco-*`
> and Qwen3-Reranker give unbounded numbers. The order is what matters; choose a threshold for each model
> separately.

| Parameter | Default | |
|---|---|---|
| `top_n` | all | Return only this many best documents |
| `return_documents` | `false` | Add the text to each result, as `"document": {"text": …}` |
| `prompt` | that of the model | Instruction in place of the model's own, such as "Given a question, find the paragraph of the contract that answers it". Useful for Qwen3-Reranker; models without a chat template get it in front of the query |
| `prompt_name` | that of the model | A prompt stored with the model, by name |
| `truncate` | `false` | Cut a document that is too long together with the query. Without it such a document is an error |

**Several queries** fit into one request in the form of all other models: `input` is an object with `query`
and `documents`, or a list of them, and `data` has an entry with `results` for each.
[Background jobs](background-jobs.md) return their results in this form too.

| Option | Default | |
|---|---|---|
| `--weights` | required | Name on Hugging Face, or a folder |
| `--device` | `auto` | |
| `--half` | off | 16-bit floats; on a GPU [1.6 to 4 times faster](batching.md#on-a-gpu) for MiniLM and BGE |
| `--compile` | off | Compile the network with `torch.compile`; [for small models on an NVIDIA GPU](batching.md#compiled-networks) |
| `--no-packing` | | Pad batches, as without an NVIDIA GPU or `--half`; see [batches without padding](batching.md#batches-without-padding) |

With `--half` on an NVIDIA GPU, Qwen3-Reranker computes the instruction and the query [once for all documents of a
batch](batching.md#common-beginnings), which makes it 1.7 to 3.3 times faster.

> [!NOTE]
> 16-bit models, such as Qwen3-Reranker, give a slightly different score when other documents share the
> batch, in sentence-transformers as well: by up to 0.3 on a scale of about -12 to 8. Documents with nearly
> equal scores may change places.

## transformers

BERT and other models of [transformers](https://github.com/huggingface/transformers) trained to classify
texts, at `/v1/classify`, or to find entities in them, at `/v1/ner`. The weights decide which of the two
it is. Weights for other tasks are refused at startup.

| Option | Default | |
|---|---|---|
| `--weights` | required | A name on Hugging Face, or a folder |
| `--device` | `auto` | PyTorch device |
| `--half` | off | 16-bit floats, meant for GPUs |
| `--compile` | off | Compile the network with `torch.compile`; [for small models on an NVIDIA GPU](batching.md#compiled-networks) |
| `--no-packing` | | Pad batches, as without an NVIDIA GPU or `--half`; see [batches without padding](batching.md#batches-without-padding) |

Both tasks take one text per input. A text over the limit of the model, often 512 tokens, is answered
with 400; `truncate=true` cuts it instead.

### Text classification

Takes `top_k` and answers as in [YOLO classification](#classification). As in the pipeline of
transformers, the scores add up to 1, unless the weights say that a text can have several labels; then
each score stands alone. For a regression model, `score` is its output.

### Entities

`aggregation` chooses how tokens are joined into entities. The strategies are those of transformers:

| `aggregation` | |
|---|---|
| `simple` (default) | Joins neighbors with the same label. May split a word if its parts got different ones |
| `first`, `average`, `max` | Give each word one label: that of its first token, of the average, or of its surest token |

```json
{
  "index": 0, "object": "ner",
  "entities": [
    {"label": "PER", "score": 0.9945, "text": "Anna", "start": 0, "end": 4},
    {"label": "LOC", "score": 0.9992, "text": "Berlin", "start": 14, "end": 20}
  ]
}
```

`start` and `end` count characters of the input, so that `text` is `input[start:end]` in Python.

> [!NOTE]
> In languages whose strings are UTF-16, such as JavaScript, emoji before the entity shift these positions.

## Speech

Turns recordings into text with the [GigaAM](https://github.com/salute-developers/GigaAM) models, which know
Russian and English. They run on ONNX Runtime through [onnx-asr](https://github.com/istupakov/onnx-asr),
without PyTorch or an installed FFmpeg.

```bash
pip install "anybatch[speech]"
anybatch serve speech
curl localhost:8000/v1/transcribe -F file=@call.mp3 -F word_timestamps=true
```

A recording is cut at its pauses into clips of up to 20 seconds, and the clips of all requests share
batches. So one long recording is also computed in batches. Speech without a pause is cut at 20 seconds
anyway, so a batch never holds more than 16 clips of 20 seconds; `--max-batch-size` lowers their number.

| Option | Default | |
|---|---|---|
| `--weights` | `gigaam-v4-e2e-ctc` | A model from the table below |
| `--device` | `auto` | `cpu`, `cuda`, or `cuda:1`; a GPU needs [another package](#onnx) |
| `--quantization` | none | `int8` takes a file 4 times smaller, meant for the CPU. The text changes a little |
| `--max-audio-minutes` | 60 | Longest recording to accept. An hour takes 230 MB of memory once decoded |
| `--max-clip-seconds` | 20 | Longest clip, up to 25. Less takes less memory, but cuts more sentences in the middle |
| `--model-dir` | the cache of Hugging Face | Folder with the files of the model; downloaded there if the folder does not exist |
| `--vad-dir` | the cache of Hugging Face | The same for Silero VAD, which finds the speech |

| Part of the name | |
|---|---|
| `gigaam-v4`, `gigaam-v3` | The version. `v3` knows only Russian |
| `-e2e` | Punctuation, capital letters, and digits: `Мой заказ №21`. Without it, lowercase words |
| `-ctc`, `-rnnt` | `ctc` reads a whole batch in one pass. `rnnt` makes [slightly fewer mistakes](https://huggingface.co/ai-sage/GigaAM-v4), but is slower: it finds the words one after another |

Recordings per second on an RTX 5060 Ti with 16 CPU cores, for 128 Russian recordings of 11 seconds on
average from FLEURS. The first number is calling onnx-asr for each request, the second is this preset:

| | 1 client | 8 clients | 32 clients | 64 clients |
|---|---|---|---|---|
| `gigaam-v4-e2e-ctc` | 24 → 27 | 24 → 106 | 22 → 98 | 24 → 102 |
| `gigaam-v4-e2e-rnnt` | 14 → 18 | 14 → 59 | 13 → 66 | 14 → 70 |

All 128 texts and their times were the same as those of onnx-asr. One recording of 26 minutes took 3.7
seconds with `ctc` and 4.1 with `rnnt`.

| Parameter | Default | |
|---|---|---|
| `word_timestamps` | `false` | Add the start and the end of every word |

```json
{
  "text": "Добрый день. Меня зовут Ирина. Чем я могу вам помочь?",
  "duration": 5.65,
  "segments": [
    {
      "start": 0.26, "end": 2.78, "text": "Добрый день. Меня зовут Ирина.",
      "words": [{"word": "Добрый", "start": 0.54, "end": 0.9}, {"word": "день.", "start": 1.02, "end": 1.18}]
    }
  ]
}
```

The example shows the first segment and two of its words. All times are in seconds from the start of the recording; those of words are
exact to about 0.04 seconds. A recording without speech gives an empty `text` and no `segments`.

WAV, MP3, AAC, FLAC, OGG, MP4 (M4A), and WebM are accepted, with any sample rate; several channels are mixed into
one. Of a video, the sound is taken.

Long recordings need other limits than photos. A request may take 64 MB and 60 seconds, which
[`--max-body-mb` and `--timeout`](production.md#options) change; for archives, use
[background jobs](background-jobs.md).

> [!NOTE]
> GigaAM v3 and `int8` files give slightly different text for a clip when others are in its batch, so they
> take one clip at a time. `--max-batch-size` turns batches on for them.

## scikit-learn

Any model with the scikit-learn interface, saved with joblib or pickle. Pipelines work, and so do the
scikit-learn classes of XGBoost, LightGBM, and CatBoost, if those packages are installed. Classifiers
are served at `/v1/classify`, everything else at `/v1/predict`.

> [!WARNING]
> Loading such a file runs code stored in it. Serve only files you trust.

| Option | Default | |
|---|---|---|
| `--weights` | from the file name | The model file |
| `--labels` | from the model | Class names of a classifier, in the order of its `classes_` |

One input is a row: a list of values in the order of the training data. If the model was trained on a
data frame, an object with the column names works too. `null` is a missing value.

<div class="tabs" markdown>

```bash title="curl"
curl localhost:8000/v1/classify -H "Content-Type: application/json" \
  -d '{"input": [[5.1, 3.5, 1.4, 0.2], [6.2, 2.9, 4.3, 1.3]], "top_k": 1}'
```

```python title="Python"
client.classify_many([[5.1, 3.5, 1.4, 0.2], [6.2, 2.9, 4.3, 1.3]], top_k=1)
```

</div>

A classifier answers as in [YOLO classification](#classification) and takes `top_k`. For a model
without probabilities, such as `LinearSVC`, `score` is `null`. Other models take no parameters and
return the prediction in `output`:

```json
{"index": 0, "object": "prediction", "output": 0.21625189892792174}
```

## ONNX

Models exported to ONNX, on ONNX Runtime.

| Option | Default | |
|---|---|---|
| `--weights` | from the file name | The `.onnx` file |
| `--device` | `auto` | `cpu`, `cuda`, or `cuda:1`; `auto` takes a GPU if ONNX Runtime can use one |
| `--imgsz` | size of the export | Longer side of the image, only for YOLO exported with dynamic sizes |

To run on a GPU, replace the package `onnxruntime` with `onnxruntime-gpu` and the libraries of CUDA:

```bash
pip uninstall -y onnxruntime
pip install "onnxruntime-gpu[cuda,cudnn]"
```

The extras matter even next to PyTorch, which does not bring all the libraries that ONNX Runtime needs.

> [!IMPORTANT]
> The first axis of every input and output must be the batch. A model exported for a batch of 1 works,
> but its requests are not batched, and the server logs `onnx_batching_disabled` at startup. A larger
> fixed batch is refused.

The telemetry of ONNX Runtime is [off](production.md#telemetry-of-onnx-runtime).

### Exported YOLO

A file exported by ultralytics has the endpoint, parameters, and response of [its `.pt` weights](#yolo).
Export it with a dynamic batch:

```bash
yolo export model=yolo11n.pt format=onnx dynamic=True
anybatch serve yolo11n.onnx
```

This needs both extras, `anybatch[onnx,yolo]`: ultralytics (AGPL-3.0) still computes boxes and masks.
If you export with `nms=True`, add `batch=16`, because such a file handles only as many images at once
as it was exported for. The parameter `iou` then has no effect.

### Other models

Any other model takes numbers and returns numbers at `/v1/predict`, without parameters. Preprocessing
is up to the client. One input is one item without the batch axis: a nested list, or an object by name
if the model has several inputs. `/docs` shows what your model expects.

```bash
curl localhost:8000/v1/predict -H "Content-Type: application/json" \
  -d '{"input": [{"input_ids": [101, 7592, 102], "attention_mask": [1, 1, 1]}]}'
```

`output` has the output of the model, or an object by name if there are several:

```json
{"index": 0, "object": "prediction", "output": {"label": 0, "probabilities": [0.98, 0.02, 0.0]}}
```

> [!TIP]
> Only items of equal shapes share a batch, so pad texts to a few lengths rather than to any length.
