"""Compare a preset with the naive way and with itself without batching.

Starts several servers, one after another, and loads each of them::

    naive           the library is called for each request
    batch 1         the preset with --max-batch-size 1
    batched         the preset with its defaults
    2 API servers   the same with HTTP in processes of its own
    options         the preset with the options given in --options

Run it on the machine with the GPU, with nothing else running::

    uv run --all-extras python benchmarks/compare.py yolo
    uv run --all-extras python benchmarks/compare.py easyocr --files scans/*.png
    uv run --all-extras python benchmarks/compare.py paddleocr
    uv run --all-extras python benchmarks/compare.py embeddings
    uv run --all-extras python benchmarks/compare.py transformers
    uv run --all-extras python benchmarks/compare.py speech
    uv run --all-extras python benchmarks/compare.py embeddings --servers naive,batched --options=--half

Without ``--files`` it uses the two sample photos of ultralytics, drawn pages of
text, made-up texts of 1 to 200 words, or recordings of synthetic voices. The report goes to the terminal as Markdown, ready to be pasted, and
the raw numbers to a JSON file.
"""

import argparse
import asyncio
import json
import os
import platform
import random
import shlex
import socket
import subprocess
import sys
import tempfile
import time
import wave
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from anybatch.bench import BenchError, LevelResult, Payload, file_payload, find_endpoint, run_level

NAIVE = Path(__file__).with_name("naive.py")
NAIVE_SPEECH = Path(__file__).with_name("naive_speech.py")
DEFAULT_WEIGHTS = {
    "yolo": "yolo11n.pt",
    "embeddings": "intfloat/multilingual-e5-small",
    "transformers": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
    "speech": "gigaam-v4-e2e-ctc",
}
TEXT_PRESETS = ("embeddings", "transformers")
# Taken before sample_files() imports ultralytics, which sets OMP_NUM_THREADS=1.
# Servers that inherit it would run PyTorch on one CPU thread.
SERVER_ENVIRONMENT = dict(os.environ)


def variants(preset: str, weights: str, langs: str, device: str, extra: list[str]) -> dict[str, list[str]]:
    """List the servers to compare.

    Parameters
    ----------
    preset : str
        ``"yolo"``, ``"easyocr"``, ``"paddleocr"``, ``"embeddings"``,
        ``"transformers"``, or ``"speech"``.
    weights : str
        Weights of YOLO, or of a model for texts or speech.
    langs : str
        Languages of EasyOCR, or the one of PaddleOCR.
    device : str
        PyTorch device.
    extra : list[str]
        Options of ``anybatch serve`` for one more server; empty for none.

    Returns
    -------
    dict[str, list[str]]
        Arguments of ``anybatch serve`` by name.
    """
    naive, option, value = {
        "yolo": ("NaiveYolo", "--weights", weights),
        "easyocr": ("NaiveEasyOcr", "--langs", langs),
        "paddleocr": ("NaivePaddleOcr", "--lang", langs),
        "embeddings": ("NaiveEmbeddings", "--weights", weights),
        "transformers": ("NaiveTransformers", "--weights", weights),
        "speech": ("NaiveSpeech", "--weights", weights),
    }[preset]
    options = [option, value, "--device", device]
    servers = {
        "naive": [f"{NAIVE_SPEECH if preset == 'speech' else NAIVE}:{naive}", *options],
        "batch 1": [preset, *options, "--max-batch-size", "1"],
        "batched": [preset, *options],
        "2 API servers": [preset, *options, "--api-server-count", "2"],
    }
    if extra:
        servers[" ".join(extra)] = [preset, *options, *extra]
    return servers


@contextmanager
def serving(arguments: list[str], log: Path) -> Generator[str, None, None]:
    """Run a server for the duration of the block.

    Parameters
    ----------
    arguments : list[str]
        Arguments of ``anybatch serve``.
    log : Path
        File for its output.

    Yields
    ------
    str
        Address of the server, ready for requests.

    Raises
    ------
    BenchError
        If it does not start.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    url = f"http://127.0.0.1:{port}"
    command = [sys.executable, "-m", "anybatch.cli", "serve", *arguments, "--port", str(port), "--max-pending", "1024"]
    with (
        log.open("w") as output,
        subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=SERVER_ENVIRONMENT) as process,
    ):
        try:
            while True:
                if process.poll() is not None:
                    raise BenchError(f"The server stopped: {log.read_text()[-2000:]}")
                try:
                    _ = asyncio.run(find_endpoint(url))
                    break
                except BenchError:
                    time.sleep(0.2)
            yield url
        finally:
            process.terminate()


def text_payload(text: str) -> Payload:
    """Build a request for one text.

    Parameters
    ----------
    text : str
        The text.

    Returns
    -------
    Payload
        A JSON body.
    """
    return Payload("application/json", json.dumps({"input": text}).encode())


def sample_texts() -> list[str]:
    """Make up texts, most of them short and a few long.

    Returns
    -------
    list[str]
        The same 200 texts every time.
    """
    generator = random.Random(0)
    words = ["invoice", "total", "quick", "delivery", "warehouse", "order", "payment", "goods", "from", "the"]
    lengths = [min(200, max(1, round(generator.lognormvariate(3, 1)))) for _ in range(200)]
    return [" ".join(generator.choices(words, k=length)) for length in lengths]


def sample_files(preset: str, folder: Path) -> list[Path]:
    """Provide images or recordings when the user gives none.

    Parameters
    ----------
    preset : str
        Preset to feed.
    folder : Path
        Where to write drawn pages and recordings.

    Returns
    -------
    list[Path]
        Files. All presets get inputs of different sizes, because equal ones
        would batch better than real traffic does.
    """
    if preset == "yolo":
        from ultralytics.utils import ASSETS

        return [ASSETS / "bus.jpg", ASSETS / "zidane.jpg"]
    paths: list[Path] = []
    if preset == "speech":
        from huggingface_hub import hf_hub_download

        from anybatch.presets.audio import SAMPLE_RATE, AudioDecoder

        for voice in ("denis", "dmitri", "irina", "natasha", "ruslan"):
            source = hf_hub_download("rhasspy/piper-voices", f"ru/ru_RU/{voice}/medium/samples/speaker_0.mp3")
            samples = np.asarray(AudioDecoder().decode(Path(source).read_bytes()))
            for seconds in (3, 8, 60):
                paths.append(folder / f"{voice}-{seconds}.wav")
                with wave.open(str(paths[-1]), "wb") as file:
                    file.setnchannels(1)
                    file.setsampwidth(2)
                    file.setframerate(SAMPLE_RATE)
                    file.writeframes((samples[: seconds * SAMPLE_RATE] * 32767).astype("<i2").tobytes())
        return paths
    for number, lines in enumerate((4, 12, 25)):
        page = Image.new("RGB", (900, 60 + 50 * lines), "white")
        draw = ImageDraw.Draw(page)
        for line in range(lines):
            text = f"Item {line + 1}: quantity {line * 7 % 13}, total {line * 137 % 1000}.50"
            draw.text((40, 30 + 50 * line), text[: 18 + line * 5 % 24], "black", ImageFont.load_default(28))
        paths.append(folder / f"page{number}.png")
        page.save(paths[-1])
    return paths


async def measure(url: str, payloads: list[Payload], levels: list[int], seconds: float) -> list[LevelResult]:
    """Load one server at every level.

    Parameters
    ----------
    url : str
        Address of the server.
    payloads : list[Payload]
        Requests to send.
    levels : list[int]
        Numbers of clients.
    seconds : float
        Duration of each measurement.

    Returns
    -------
    list[LevelResult]
        Results in the order of `levels`.
    """
    _, path = await find_endpoint(url)
    return [
        await run_level(url, path, payloads, concurrency=level, seconds=seconds, warmup_seconds=3) for level in levels
    ]


def describe_machine(device: str) -> str:
    """Name what the numbers depend on.

    Parameters
    ----------
    device : str
        PyTorch device of the benchmark.

    Returns
    -------
    str
        One line: device, CPU cores, versions.
    """
    name = torch.cuda.get_device_name(device) if device.startswith("cuda") else "CPU"
    return f"{name}, {os.cpu_count()} CPU cores, torch {torch.__version__}, Python {platform.python_version()}"


def report(results: dict[str, list[LevelResult]]) -> str:
    """Write the comparison as a Markdown table.

    Parameters
    ----------
    results : dict[str, list[LevelResult]]
        Results by variant.

    Returns
    -------
    str
        The table.
    """
    rows = [
        "| clients | server | req/s | vs naive | p50 ms | p95 ms | mean batch | model busy | CPU cores | errors |",
        "|---:|---|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    for position, base in enumerate(results["naive"]):
        for name, levels in results.items():
            level = levels[position]
            batch = ", ".join(f"{stage} {load.mean_batch:.1f}" for stage, load in level.stages.items())
            speed = level.requests_per_second
            rate = f"{speed:.3g}" if speed < 100 else f"{speed:.0f}"
            cores = "-" if level.server_cpu_cores is None else f"{level.server_cpu_cores:.1f}"
            rows.append(
                f"| {level.concurrency} | {name} | {rate} "
                + f"| {level.requests_per_second / base.requests_per_second:.2f}x "
                + f"| {level.p50_ms:.0f} | {level.p95_ms:.0f} | {batch} "
                + f"| {sum(load.busy for load in level.stages.values()):.0%} | {cores} | {sum(level.errors.values())} |"
            )
    return "\n".join(rows)


def main() -> None:
    """Run the comparison."""
    parser = argparse.ArgumentParser(description="Compare a preset with the naive way of serving the model.")
    _ = parser.add_argument("preset", choices=["yolo", "easyocr", "paddleocr", "speech", *TEXT_PRESETS])
    _ = parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        help="images, recordings, or files with one text each, to send; default: samples",
    )
    _ = parser.add_argument("--weights", help="weights of yolo, embeddings, transformers, or speech")
    _ = parser.add_argument("--langs", default="en", help="languages of easyocr, or the one of paddleocr")
    _ = parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    _ = parser.add_argument("--concurrency", default="1,8,32,64")
    _ = parser.add_argument("--seconds", type=float, default=15)
    _ = parser.add_argument("--options", default="", help='options of one more server, such as --options="--half"')
    _ = parser.add_argument("--servers", help="servers to compare, such as naive,batched; default: all")
    _ = parser.add_argument("--output", type=Path, help="JSON file; default: bench-<preset>.json")
    options = parser.parse_args()
    levels = [int(level) for level in options.concurrency.split(",")]
    weights = options.weights or DEFAULT_WEIGHTS.get(options.preset, "")
    extra = shlex.split(options.options)
    servers = variants(options.preset, weights, options.langs, options.device, extra)
    if options.servers:
        chosen = {"naive", *options.servers.split(",")}
        if unknown := chosen - servers.keys():
            parser.error(f"unknown servers: {', '.join(sorted(unknown))}; there are {', '.join(servers)}")
        # The report compares with the naive server, and --options asks for its server by itself.
        servers = {name: serve for name, serve in servers.items() if name in chosen or name == " ".join(extra)}
    results: dict[str, list[LevelResult]] = {}
    with tempfile.TemporaryDirectory() as folder:
        if options.preset in TEXT_PRESETS:
            texts = [path.read_text(encoding="utf-8") for path in options.files] if options.files else sample_texts()
            payloads = [text_payload(text) for text in texts]
        else:
            files = options.files or sample_files(options.preset, Path(folder))
            payloads = [file_payload(file, {}) for file in files]
        for name, arguments in servers.items():
            print(f"{name} ...", file=sys.stderr, flush=True)
            with serving(arguments, Path(folder) / "server.log") as url:
                results[name] = asyncio.run(measure(url, payloads, levels, options.seconds))
    machine = describe_machine(options.device)
    model = weights or f"{options.preset} ({options.langs})"
    print(f"**{model}**, {len(payloads)} inputs, {options.seconds:g} s per level. {machine}\n\n{report(results)}")
    output = options.output or Path(f"bench-{options.preset}.json")
    raw = {name: [asdict(level) for level in levels] for name, levels in results.items()}
    _ = output.write_text(json.dumps({"model": model, "machine": machine, "results": raw}, indent=2))
    print(f"\nRaw numbers: {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
