# An image with one or more presets, for the CPU or for NVIDIA GPUs:
#
#   docker build -t anybatch:onnx --build-arg PRESETS=onnx .
#   docker build -t anybatch:yolo-gpu --build-arg PRESETS=yolo --build-arg DEVICE=gpu .
#   docker build -t anybatch:yolo-fast --build-arg PRESETS=yolo,tensorrt --build-arg DEVICE=gpu .
#
# Versions come from uv.lock, except PyTorch for the CPU, which is the same
# version from PyTorch's own index, and onnxruntime-gpu.

ARG BASE=python:3.12-slim

FROM ${BASE} AS build
# Extras of the package, separated by commas; empty for a model of your own.
ARG PRESETS=
# cpu or gpu.
ARG DEVICE=cpu
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_INSTALL_DIR=/opt/python VIRTUAL_ENV=/opt/anybatch
RUN pip install --no-cache-dir --root-user-action=ignore "uv>=0.11.32,<0.12"
# Networks for small inputs wait for Python, and that of the base image is
# slower: embeddings on a GPU lost 5-10% of their throughput with it.
RUN uv python install --no-bin 3.12
WORKDIR /build
COPY pyproject.toml uv.lock ./
COPY client/pyproject.toml client/
RUN --mount=type=cache,target=/root/.cache/uv <<'SH'
set -eu
case "$DEVICE" in
    # Without this, PyPI's PyTorch brings gigabytes of CUDA libraries.
    cpu) export UV_TORCH_BACKEND=cpu ;;
    gpu) ;;
    *) echo "DEVICE is cpu or gpu, not '$DEVICE'" >&2; exit 1 ;;
esac
extras="--extra redis --extra otel"
for preset in $(echo "$PRESETS" | tr , ' '); do extras="$extras --extra $preset"; done

# Constraints fix the versions without installing what is not needed, such as
# the CUDA libraries that uv.lock has for PyTorch.
uv export --quiet --locked --all-extras --no-dev --no-emit-workspace --no-hashes > constraints.txt
# OpenCV with windows needs system libraries that this image has not.
opencv="$(sed -n 's/^opencv-python==\([^ ;]*\).*/\1/p' constraints.txt)"
echo "opencv-python; sys_platform == 'never'" > overrides.txt
# With pip, so that an image built on this one can add packages.
uv venv --quiet --seed --managed-python --python 3.12 "$VIRTUAL_ENV"
uv pip install --constraints constraints.txt --overrides overrides.txt $extras \
    --requirements pyproject.toml "opencv-python-headless==$opencv"

onnxruntime="$(uv pip freeze | sed -n 's/^onnxruntime==//p')"
if [ "$DEVICE" = gpu ] && [ -n "$onnxruntime" ]; then
    # Both packages have the same files, so one has to go first.
    uv pip uninstall onnxruntime
    uv pip install "onnxruntime-gpu[cuda,cudnn]==$onnxruntime"
fi
# The package of TensorRT for Linux has the libraries for Windows too, 1.9 GB.
rm -f "$VIRTUAL_ENV"/lib/python3.12/site-packages/tensorrt_libs/*_win_*
SH
COPY README.md LICENSE ./
COPY src src
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --no-deps .

FROM ${BASE}
COPY --from=build /opt/python /opt/python
COPY --from=build /opt/anybatch /opt/anybatch
# Weights that a preset downloads are kept in the home directory, and YOLO's in
# the working directory. Both are /data, so one volume keeps them all.
RUN useradd --uid 1000 --home-dir /data --no-create-home anybatch && install --directory --owner=anybatch --group=anybatch /data
USER anybatch
WORKDIR /data
VOLUME /data
ENV HOME=/data PATH=/opt/anybatch/bin:$PATH PYTHONUNBUFFERED=1 ANYBATCH_HOST=0.0.0.0 ANYBATCH_LOG_FORMAT=json
EXPOSE 8000
# The port opens once the model is loaded, which may take minutes.
HEALTHCHECK --start-period=10m --start-interval=2s --interval=30s --timeout=5s CMD \
    ["python", "-c", "import os, urllib.request as r; r.urlopen(f\"http://127.0.0.1:{os.environ.get('ANYBATCH_PORT', 8000)}/health\", timeout=4)"]
ENTRYPOINT ["anybatch", "serve"]
