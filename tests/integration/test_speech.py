"""GigaAM models, compared with ``onnx-asr``, which reads one recording at a time.

Downloads the networks, 1.8 GB, and samples of synthetic voices from Hugging Face.
"""

import asyncio
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx_asr
import pytest
from huggingface_hub import hf_hub_download

from anybatch import Engine
from anybatch.presets import speech
from anybatch.presets.audio import SAMPLE_RATE, AudioDecoder, Waveform

pytestmark = [pytest.mark.integration, pytest.mark.anyio]

VOICES = ("denis", "dmitri", "irina", "natasha", "ruslan")


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="module")
def recordings() -> list[Waveform]:
    paths = [
        hf_hub_download("rhasspy/piper-voices", f"ru/ru_RU/{voice}/medium/samples/speaker_0.mp3") for voice in VOICES
    ]
    voices = [np.asarray(AudioDecoder().decode(Path(path).read_bytes())) for path in paths]
    pause = np.zeros(SAMPLE_RATE, dtype=np.float32)
    # Several lengths: each voice alone, cut off, and all of them in one recording.
    return [
        *voices,
        *(voice[: 3 * SAMPLE_RATE] for voice in voices),
        np.concatenate([x for v in voices for x in (v, pause)]),
    ]


@pytest.mark.parametrize("weights", ["gigaam-v4-e2e-ctc", "gigaam-v4-e2e-rnnt"])
async def test_matches_onnx_asr(weights: str, recordings: list[Waveform]) -> None:
    cpu = ["CPUExecutionProvider"]
    reference = (
        onnx_asr.load_model(weights, providers=cpu)
        .with_timestamps()
        .with_vad(onnx_asr.load_vad("silero", providers=cpu), min_silence_duration_ms=500)
    )
    expected = [list(reference.recognize(recording, batch_size=1)) for recording in recordings]

    async with Engine(speech.create(weights, device="cpu")) as engine:
        records = [engine.new_request() for _ in recordings]
        results = await asyncio.gather(
            *(
                engine.infer_many([recording], {"word_timestamps": True}, request=record)
                for recording, record in zip(recordings, records, strict=True)
            )
        )

    for segments, (result,) in zip(expected, results, strict=True):
        found = cast(dict[str, Any], result)["segments"]
        assert [segment["text"] for segment in found] == [segment.text for segment in segments]
        for segment, wanted in zip(found, segments, strict=True):
            assert (segment["start"], segment["end"]) == (round(wanted.start, 2), round(wanted.end, 2))
            assert " ".join(word["word"] for word in segment["words"]) == segment["text"]
            times = [time for word in segment["words"] for time in (word["start"], word["end"])]
            assert times == sorted(times)
            assert segment["start"] <= times[0] and times[-1] <= segment["end"]
    assert "Радуга" in str(results[0][0])
    # Otherwise nothing was compared: clips of different recordings have to meet in a batch.
    assert max(record.stages["forward"].largest_batch for record in records) > 1
