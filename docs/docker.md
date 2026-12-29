# Docker

Ready-made images are on [Docker Hub](https://hub.docker.com/r/vasilypht/anybatch), for x86-64 machines. This one
reads text in images on the CPU:

```bash
docker run -p 127.0.0.1:8000:8000 -v anybatch:/data vasilypht/anybatch paddleocr
```

| Tag | Presets | Device | Download | On the disk |
|---|---|---|---:|---:|
| `latest` | All except `yolo` | CPU | 0.7 GB | 3.3 GB |
| `gpu` | All except `yolo` | NVIDIA GPU | 4.0 GB | 11.8 GB |
| `yolo` | All | CPU | 0.7 GB | 3.3 GB |
| `yolo-gpu` | All | NVIDIA GPU | 4.0 GB | 11.8 GB |

These tags move to every new release. To stay on one version, name it: `0.0.8`, `0.0.8-gpu`, `0.0.8-yolo`,
`0.0.8-yolo-gpu`. YOLO has images of its own because of [its license](#licenses). TensorRT is in none of them;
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
    image: vasilypht/anybatch:0.0.8
    command: paddleocr
    ports: ["127.0.0.1:8000:8000"]
    volumes: ["weights:/data"]
    restart: unless-stopped
    stop_grace_period: 1m # Time to finish the requests that are running.

  detect:
    image: vasilypht/anybatch:0.0.8-yolo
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
    image: vasilypht/anybatch:0.0.8-yolo-gpu
    command: yolo11n.pt --half
    gpus: all
```

To choose one of several GPUs, write its number instead of `all`:

```yaml
    gpus:
      - driver: nvidia
        device_ids: ["0"]
```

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

### For production

This file has everything a server that others use needs: HTTPS, API keys, background jobs, logs that do not fill the
disk, limits, and containers with as few rights as possible. Only the proxy is reachable from outside.

```yaml title="compose.yaml"
name: anybatch

x-model: &model # The same for every model.
  restart: unless-stopped
  stop_grace_period: 1m # Time to finish the requests that are running.
  mem_limit: 4g # A leak or a huge input stops this container, not the machine.
  read_only: true # Only /data and /tmp can be written to.
  tmpfs: [/tmp]
  cap_drop: [ALL]
  security_opt: ["no-new-privileges:true"]
  volumes: ["data:/data"]
  secrets: [clients]
  logging: &logging
    driver: json-file
    options: {max-size: 10m, max-file: "5"} # Without it, logs grow forever.

x-settings: &settings
  ANYBATCH_API_KEYS_FILE: /run/secrets/clients
  ANYBATCH_MAX_PENDING: 256 # Unfinished inputs before the server answers 429.
  ANYBATCH_TIMEOUT: 60 # Seconds before it answers 504.
  ANYBATCH_LOG_FORMAT: json # Or console, for people.
  ANYBATCH_LOG_LEVEL: info # Or debug, warning, error.
  ANYBATCH_ACCESS_LOG_SAMPLE: 0.01 # Share of successful requests; 1 logs all.
  ANYBATCH_SLOW_REQUEST_MS: 1000 # Slower requests and errors are always logged.

services:
  ocr:
    <<: *model
    image: vasilypht/anybatch:0.0.8
    command: paddleocr
    environment:
      <<: *settings
      ANYBATCH_JOBS_DIR: /data/jobs-ocr # Every model needs a directory of its own.

  detect:
    <<: *model
    image: vasilypht/anybatch:0.0.8-yolo
    command: yolo11n.pt
    environment:
      <<: *settings
      ANYBATCH_JOBS_DIR: /data/jobs-detect

  proxy:
    image: caddy:2
    ports: ["80:80", "443:443"]
    environment:
      DOMAIN: ${DOMAIN:?Set DOMAIN in the file .env}
    configs:
      - {source: caddyfile, target: /etc/caddy/Caddyfile}
    volumes: ["certificates:/data"]
    depends_on:
      ocr: {condition: service_healthy}
      detect: {condition: service_healthy}
    restart: unless-stopped
    logging: *logging

configs:
  caddyfile:
    # Everything else, such as /metrics and /playground, stays inside.
    content: |
      {$$DOMAIN} {
        @ocr path /v1/ocr /v1/jobs/ocr-*
        handle @ocr {
          reverse_proxy ocr:8000
        }
        @detect path /v1/detect /v1/jobs/detect-*
        handle @detect {
          reverse_proxy detect:8000
        }
        handle {
          respond 404
        }
      }

secrets:
  clients:
    file: ./clients.keys # One `name: key` per line.

volumes:
  data: # Downloaded weights and background jobs.
  certificates:
```

Before the first start, point the domain at the machine, and create the key and the file `.env`:

```bash
echo "DOMAIN=models.example.com" > .env
echo "my-app: $(openssl rand -hex 32)" > clients.keys
# The user in the container has the id 1000.
sudo chown 1000 clients.keys && sudo chmod 400 clients.keys

docker compose up --detach --wait
curl https://models.example.com/v1/ocr \
  -H "Authorization: Bearer <key>" -F file=@receipt.png
```

[Caddy](https://caddyserver.com/docs/automatic-https) gets the certificate by itself and renews it. To try the file
on your own machine, set `DOMAIN=localhost` and add `--insecure` to `curl`.

- **Logs:** `docker compose logs --follow ocr` shows them. What they contain is described in
  [Running in production](production.md#logs).
- **After a change in the rules of the proxy,** run `docker compose up --detach --force-recreate proxy`: Compose does
  not notice it by itself.
- **Metrics** are at `http://ocr:8000/metrics` for a Prometheus in the same file. There is a ready-made
  [dashboard for Grafana](production.md#dashboard-for-grafana).
- **Memory:** 4 GB is a start. Look at `docker stats` under load and leave a margin.
- **A model of your own:** mount it with `- ./my_model.py:/app/my_model.py:ro` and set `command: /app/my_model.py`.
  A list of `volumes` in a service replaces the common one, so repeat `data:/data` there. In the proxy, its path is
  `/v1/` and the [task](writing-models.md) of the model.
- **On a GPU:** take an image for GPUs and add `gpus: all`, as above.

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
| `PRESETS` | none | [Presets](presets.md) to install, separated by commas: `yolo`, `easyocr`, `paddleocr`, `timm`, `embeddings`, `rerank`, `transformers`, `speech`, `sklearn`, `onnx`; and `tensorrt` for [`--tensorrt`](batching.md#tensorrt-for-yolo) |
| `DEVICE` | `cpu` | `cpu` or `gpu` |

Versions of packages come from `uv.lock`. Every image can also keep
[jobs in Redis](background-jobs.md#several-servers) and send [traces](production.md#tracing).

An image with ONNX, PaddleOCR, and scikit-learn takes 1.4 GB, and one with all PyTorch presets for
the CPU 2.8 GB. With `DEVICE=gpu` and PyTorch it is about 10 GB, most of it CUDA.

## A model of your own

Start from a ready-made image, or from a smaller one that you [built](#build-an-image) without presets, and add
your model, and the packages that the image lacks:

```dockerfile
FROM vasilypht/anybatch:0.0.8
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

All ready-made images, and any you build with the preset `speech`, contain the video codecs
[x264](https://www.videolan.org/developers/x264.html) and [x265](https://www.x265.org/) under GPL-2.0-or-later. They
come with [PyAV](https://github.com/PyAV-Org/PyAV), which reads the recordings; anybatch does not use them.

The images for GPUs contain libraries of NVIDIA, such as CUDA and cuDNN, under NVIDIA's own licenses.
