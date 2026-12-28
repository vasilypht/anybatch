# Docker

The [Dockerfile](https://github.com/vasilypht/anybatch/blob/main/Dockerfile) builds an image with the presets you choose, for the CPU or for
NVIDIA GPUs. There are no ready-made images yet, so the first step is to build one:

```bash
git clone https://github.com/vasilypht/anybatch && cd anybatch

docker build -t anybatch:yolo --build-arg PRESETS=yolo .
docker build -t anybatch:yolo-gpu --build-arg PRESETS=yolo --build-arg DEVICE=gpu .
docker build -t anybatch:yolo-fast --build-arg PRESETS=yolo,tensorrt --build-arg DEVICE=gpu .
```

| Argument | Default | |
|---|---|---|
| `PRESETS` | none | [Presets](presets.md) to install, separated by commas: `yolo`, `easyocr`, `paddleocr`, `timm`, `embeddings`, `rerank`, `transformers`, `sklearn`, `onnx`; and `tensorrt` for [`--tensorrt`](batching.md#tensorrt-for-yolo) |
| `DEVICE` | `cpu` | `cpu` or `gpu` |

Versions of packages come from `uv.lock`. Every image can also keep
[jobs in Redis](background-jobs.md#several-servers) and send [traces](production.md#tracing).

An image with ONNX, PaddleOCR, and scikit-learn takes 1.4 GB, and one with all PyTorch presets for
the CPU 2.8 GB. With `DEVICE=gpu` and PyTorch it is about 10 GB, most of it CUDA.

## Run

What follows the name of the image is what follows `anybatch serve`:

```bash
docker run -p 127.0.0.1:8000:8000 -v anybatch:/data anybatch:yolo yolo11n.pt
docker run -p 127.0.0.1:8000:8000 -v ./models:/models:ro anybatch:yolo /models/best.pt
docker run -p 127.0.0.1:8000:8000 -v anybatch:/data --gpus all anybatch:yolo-gpu yolo11n.pt
```

> [!WARNING]
> The API is open to everyone who can reach the port. Before you publish it with `-p 8000:8000`, set
> [API keys](production.md#api-keys).

- **Weights** that a preset downloads are kept in `/data`. With a volume there, as above, they are
  downloaded once.
- **Engines of TensorRT**, which `--tensorrt` builds at the first start, are kept in `/data` too.
- **Without a network**, add `-e HF_HUB_OFFLINE=1` once the weights are on the volume. Otherwise presets
  that use Hugging Face, such as `embeddings`, keep trying to reach it: a start took two minutes instead
  of 7 seconds.
- **Settings** can be given as [variables](production.md#configuration) too, such as
  `-e ANYBATCH_API_KEYS_FILE=/run/secrets/keys`.
- **Logs** in the container are JSON, one object per line. `-e ANYBATCH_LOG_FORMAT=console` makes them
  readable for people.
- **Background jobs** need a directory on the volume: `--jobs-dir /data/jobs`.
- **The user** in the container is not root and has the id 1000. If `/data` is a directory of yours
  instead of a volume, add `--user "$(id -u)"`, so that the server can write there.
- **Health:** the container is `healthy` once the model is loaded. `docker stop` finishes the
  requests that are running; give it more than its 10 seconds with `docker stop -t 60` if yours take longer.

A GPU needs the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
on the host and a driver for CUDA 13. For several GPUs, start one container for each, with
`--gpus '"device=0"'`, `--gpus '"device=1"'`, and so on.

## A model of your own

Build an image without presets, or with the one whose packages your model uses, and add to it:

```bash
docker build -t anybatch:base .
```

```dockerfile
FROM anybatch:base
USER root
RUN pip install --no-cache-dir "joblib>=1.4" "scikit-learn>=1.6"
USER anybatch
COPY my_model.py iris.joblib /app/
CMD ["/app/my_model.py:Iris"]
```

## Licenses

> [!IMPORTANT]
> An image with the preset `yolo` contains [ultralytics](https://github.com/ultralytics/ultralytics)
> under AGPL-3.0. Passing such an image on is passing that library on, under its license.
