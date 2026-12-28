# Docker

Ready-made images are on [Docker Hub](https://hub.docker.com/r/vasilypht/anybatch), for x86-64 machines. This one
reads text in images on the CPU:

```bash
docker run -p 127.0.0.1:8000:8000 -v anybatch:/data vasilypht/anybatch paddleocr
```

| Tag | Presets | Device | Download | On the disk |
|---|---|---|---:|---:|
| `latest` | All except `yolo` | CPU | 0.7 GB | 3.1 GB |
| `gpu` | All except `yolo` | NVIDIA GPU | 3.9 GB | 11.6 GB |
| `yolo` | All | CPU | 0.7 GB | 3.1 GB |
| `yolo-gpu` | All | NVIDIA GPU | 3.9 GB | 11.6 GB |

These tags move to every new release. To stay on one version, name it: `0.0.6`, `0.0.6-gpu`, `0.0.6-yolo`,
`0.0.6-yolo-gpu`. YOLO has images of its own because of [its license](#licenses). TensorRT is in none of them;
for [`--tensorrt`](batching.md#tensorrt-for-yolo), [build an image](#build-an-image).

## Run

What follows the name of the image is what follows `anybatch serve`:

```bash
docker run -p 127.0.0.1:8000:8000 -v anybatch:/data vasilypht/anybatch:yolo yolo11n.pt
docker run -p 127.0.0.1:8000:8000 -v ./models:/models:ro vasilypht/anybatch:yolo /models/best.pt
docker run -p 127.0.0.1:8000:8000 -v anybatch:/data --gpus all vasilypht/anybatch:yolo-gpu yolo11n.pt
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

## Docker Compose

With [Compose](https://docs.docker.com/compose/) the options are in a file instead of a long command. This one starts
two models, text recognition on port 8000 and YOLO on port 8001:

```yaml title="compose.yaml"
services:
  ocr:
    image: vasilypht/anybatch:0.0.6
    command: paddleocr
    ports: ["127.0.0.1:8000:8000"]
    volumes: ["weights:/data"]
    restart: unless-stopped
    stop_grace_period: 1m # Time to finish the requests that are running.

  detect:
    image: vasilypht/anybatch:0.0.6-yolo
    command: yolo11n.pt
    ports: ["127.0.0.1:8001:8000"]
    volumes: ["weights:/data"]
    restart: unless-stopped
    stop_grace_period: 1m

volumes:
  weights: # Keeps downloaded weights between starts.
```

```bash
docker compose up --detach --wait   # returns once both models are loaded
curl localhost:8000/v1/ocr -F file=@receipt.png
docker compose logs --follow ocr
docker compose down                 # the weights stay on the volume
```

`command` is what follows `anybatch serve`. For one model, delete the other service. To update, change the version
and run `docker compose up --detach --wait` again.

### On a GPU

Take an image for GPUs and add `gpus`, which old versions of Compose do not know:

```yaml
  detect:
    image: vasilypht/anybatch:0.0.6-yolo-gpu
    command: yolo11n.pt --half
    gpus: all
```

To choose one of several GPUs, write its number instead of `all`:

```yaml
    gpus:
      - driver: nvidia
        device_ids: ["0"]
```

### Your model, settings, and keys

Mount the files of your model, give the settings as [variables](production.md#configuration), and the
[API keys](production.md#api-keys) as a secret:

```yaml title="compose.yaml"
services:
  model:
    image: vasilypht/anybatch:0.0.6
    command: /app/my_model.py
    ports: ["8000:8000"]
    volumes:
      - ./my_model.py:/app/my_model.py:ro
      - weights:/data
    environment:
      ANYBATCH_API_KEYS_FILE: /run/secrets/clients
      ANYBATCH_MAX_PENDING: 512
      ANYBATCH_JOBS_DIR: /data/jobs
    secrets: [clients]
    restart: unless-stopped
    stop_grace_period: 1m

secrets:
  clients:
    file: ./clients.keys

volumes:
  weights:
```

The user in the container has the id 1000 and must be able to read `clients.keys`. If your own id is another one,
run `sudo chown 1000 clients.keys`.

### Next to your application

Services in one file reach each other by name, so the model needs no `ports`. The application starts once the model
is loaded:

```yaml
  app:
    build: .
    environment:
      OCR_URL: http://ocr:8000
    depends_on:
      ocr: {condition: service_healthy}
```

## Build an image

The [Dockerfile](https://github.com/vasilypht/anybatch/blob/main/Dockerfile) builds a smaller image with only the
presets you need, or one with TensorRT:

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

## A model of your own

Start from a ready-made image, or from a smaller one that you [built](#build-an-image) without presets, and add
your model, and the packages that the image lacks:

```dockerfile
FROM vasilypht/anybatch:0.0.6
USER root
RUN pip install --no-cache-dir "catboost>=1.2"
USER anybatch
COPY my_model.py iris.joblib /app/
CMD ["/app/my_model.py:Iris"]
```

## Licenses

> [!IMPORTANT]
> The images `yolo` and `yolo-gpu`, and any you build with the preset `yolo`, contain [ultralytics](https://github.com/ultralytics/ultralytics)
> under AGPL-3.0. Passing such an image on is passing that library on, under its license.

The images for GPUs contain libraries of NVIDIA, such as CUDA and cuDNN, under NVIDIA's own licenses.
