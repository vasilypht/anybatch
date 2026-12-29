"""The speech preset with fake networks; real ones are in tests/integration."""

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import cast, get_args

import numpy as np
import pytest

from anybatch import Engine
from anybatch.presets import PresetError, speech
from anybatch.presets.audio import SAMPLE_RATE, AudioDecoder, Waveform


@dataclass
class FakeNetwork:
    """Hears one word per second of a clip: its loudness times ten."""

    batches: list[int]
    asr = SimpleNamespace()

    def with_timestamps(self) -> "FakeNetwork":
        return self

    def recognize(self, clips: list[Waveform]) -> list[SimpleNamespace]:
        self.batches.append(len(clips))
        return [self._hear(clip) for clip in clips]

    def _hear(self, clip: Waveform) -> SimpleNamespace:
        seconds = range(len(clip) // SAMPLE_RATE)
        tokens = [f" {round(float(clip[second * SAMPLE_RATE]) * 10)}" for second in seconds]
        if not clip.any():
            tokens, seconds = [], range(0)
        starts = [float(second) for second in seconds]
        return SimpleNamespace(
            text="".join(tokens), tokens=tokens, timestamps=starts, end_timestamps=[start + 0.5 for start in starts]
        )


class FakeVad:
    """Finds the stretches of whole seconds that are not silent."""

    def process(self, samples: Waveform) -> "FakeVad":
        self.samples = samples
        return self

    def segment(self, **options: float) -> Iterator[tuple[float, float]]:
        loud = [bool(self.samples[start]) for start in range(0, len(self.samples), SAMPLE_RATE)]
        edges = np.flatnonzero(np.diff([False, *loud, False]))
        return iter([(float(start), float(end)) for start, end in edges.reshape(-1, 2)])


@pytest.fixture
def network(monkeypatch: pytest.MonkeyPatch) -> FakeNetwork:
    fake = FakeNetwork([])
    monkeypatch.setattr(speech.onnx_asr, "load_model", lambda *_, **__: fake)
    monkeypatch.setattr(speech.onnx_asr, "load_vad", lambda *_, **__: FakeVad())
    files = SimpleNamespace(resolve_model=lambda: {"model": Path("silero_vad.onnx")})
    monkeypatch.setattr(speech, "create_vad_resolver", lambda *_, **__: files)
    monkeypatch.setattr(speech, "WholeSilero", lambda _: None)
    return fake


def sound(*levels: float) -> Waveform:
    return np.repeat(np.array(levels, dtype=np.float32), SAMPLE_RATE)


@pytest.mark.anyio
async def test_times_count_from_the_start_of_the_recording(network: FakeNetwork) -> None:
    async with Engine(speech.create(device="cpu")) as engine:
        result = await engine.infer(sound(0, 0.1, 0.2, 0, 0.3), {"word_timestamps": True})

    assert result.output == {
        "text": "1 2 3",
        "duration": 5.0,
        "segments": [
            {
                "start": 1.0,
                "end": 3.0,
                "text": "1 2",
                "words": [{"word": "1", "start": 1.0, "end": 1.5}, {"word": "2", "start": 2.0, "end": 2.5}],
            },
            {"start": 4.0, "end": 5.0, "text": "3", "words": [{"word": "3", "start": 4.0, "end": 4.5}]},
        ],
    }


@pytest.mark.anyio
async def test_words_are_left_out_unless_asked_for(network: FakeNetwork) -> None:
    async with Engine(speech.create(device="cpu")) as engine:
        result = await engine.infer(sound(0.1))

    assert result.output == {"text": "1", "duration": 1.0, "segments": [{"start": 0.0, "end": 1.0, "text": "1"}]}


@pytest.mark.anyio
async def test_silence_has_no_segments(network: FakeNetwork) -> None:
    async with Engine(speech.create(device="cpu")) as engine:
        result = await engine.infer(sound(0, 0))

    assert result.output == {"text": "", "duration": 2.0, "segments": []}


@pytest.mark.parametrize(
    ("weights", "quantization", "batches"),
    [("gigaam-v4-e2e-ctc", None, [4]), ("gigaam-v4-e2e-ctc", "int8", [1] * 4), ("gigaam-v3-ctc", None, [1] * 4)],
)
@pytest.mark.anyio
async def test_only_exact_models_share_batches(
    network: FakeNetwork, weights: str, quantization: str | None, batches: list[int]
) -> None:
    async with Engine(speech.create(weights, device="cpu", quantization=quantization)) as engine:
        network.batches.clear()  # load() runs a clip to warm up.
        results = await asyncio.gather(*(engine.infer(sound(level, 0, level)) for level in (0.1, 0.2)))

    assert [cast(dict[str, object], result.output)["text"] for result in results] == ["1 1", "2 2"]
    assert network.batches == batches


def test_limit_of_the_length_reaches_the_decoder() -> None:
    decoder = get_args(speech.create(device="cpu", max_audio_minutes=2).input_type)[1]

    assert isinstance(decoder, AudioDecoder)
    assert decoder.max_seconds == 120


def test_unknown_model_names_the_known_ones() -> None:
    with pytest.raises(PresetError, match="gigaam-v4-e2e-ctc"):
        _ = speech.create("whisper-base")


@pytest.mark.parametrize("seconds", [0, 26])
def test_clip_must_fit_the_network(seconds: float) -> None:
    with pytest.raises(PresetError, match="--max-clip-seconds"):
        _ = speech.create(device="cpu", max_clip_seconds=seconds)


def test_folder_without_the_settings_of_the_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PresetError, match="config.json"):
        speech.create(device="cpu", model_dir=str(tmp_path)).load()


def test_gpu_that_does_not_start_is_an_error(network: FakeNetwork, monkeypatch: pytest.MonkeyPatch) -> None:
    class CpuSession:
        def get_providers(self) -> list[str]:
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(speech.ort, "InferenceSession", CpuSession)
    monkeypatch.setattr(speech, "pick_gpu", lambda _: 0)
    monkeypatch.setattr(network, "asr", SimpleNamespace(encoder=CpuSession()), raising=False)

    with pytest.raises(PresetError, match="could not start"):
        speech.create(device="cuda").load()
