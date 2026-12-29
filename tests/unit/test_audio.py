"""Decoding of recordings; the files are made here with FFmpeg."""

import base64
import io
import wave
from typing import cast

import av
import numpy as np
import pytest

from anybatch import InvalidInputError
from anybatch.presets.audio import SAMPLE_RATE, AudioDecoder

SECONDS = 2


def record(container: str, codec: str, *, rate: int = 48000, layout: str = "stereo", seconds: float = SECONDS) -> bytes:
    """Encode a tone of 440 Hz."""
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(int(seconds * rate)) / rate).astype(np.float32)
    channels = 2 if layout == "stereo" else 1
    frame = av.AudioFrame.from_ndarray(np.stack([tone] * channels), format="fltp", layout=layout)
    frame.sample_rate = rate
    file = io.BytesIO()
    with av.open(file, "w", format=container) as output:
        stream = cast(av.AudioStream, output.add_stream(codec, rate=rate, layout=layout))
        for source in (frame, None):
            output.mux(stream.encode(source))
    return file.getvalue()


@pytest.mark.parametrize(
    ("container", "codec", "rate"),
    [
        ("wav", "pcm_s16le", 44100),
        ("wav", "pcm_mulaw", 8000),
        ("mp3", "mp3", 44100),
        ("adts", "aac", 48000),
        ("flac", "flac", 48000),
        ("ogg", "libopus", 48000),
        ("mp4", "aac", 48000),
        ("webm", "libopus", 48000),
    ],
)
def test_common_formats_become_one_channel_of_16_khz(container: str, codec: str, rate: int) -> None:
    samples = AudioDecoder().decode(record(container, codec, rate=rate))

    assert isinstance(samples, np.ndarray)
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    # Lossy codecs add a little silence at the ends.
    assert len(samples) == pytest.approx(SECONDS * SAMPLE_RATE, abs=0.1 * SAMPLE_RATE)
    middle = samples[SAMPLE_RATE // 2 : -SAMPLE_RATE // 2]
    spectrum = np.abs(np.fft.rfft(middle))
    assert np.argmax(spectrum) * SAMPLE_RATE / len(middle) == pytest.approx(440, abs=2)


def test_samples_of_a_16_khz_file_stay_exact() -> None:
    data = record("wav", "pcm_s16le", rate=SAMPLE_RATE, layout="mono")

    expected = np.frombuffer(data[-SECONDS * SAMPLE_RATE * 2 :], dtype="<i2").astype(np.float32) / 32768
    np.testing.assert_array_equal(AudioDecoder().decode(data), expected)


def test_base64_is_accepted() -> None:
    data = record("wav", "pcm_s16le")

    np.testing.assert_array_equal(AudioDecoder().decode(base64.b64encode(data).decode()), AudioDecoder().decode(data))


@pytest.mark.parametrize(
    "data",
    [b"", b"text", b"#EXTM3U\nhttp://localhost/a.ts", b"ffconcat version 1.0\nfile /etc/passwd", b"RIFF1234WAVEfmt "],
    ids=["empty", "text", "playlist", "list of files", "cut off"],
)
def test_other_files_are_refused(data: bytes) -> None:
    with pytest.raises(InvalidInputError, match="audio"):
        _ = AudioDecoder().decode(data)


def test_video_without_sound_is_refused() -> None:
    file = io.BytesIO()
    with av.open(file, "w", format="mp4") as output:
        stream = cast(av.VideoStream, output.add_stream("mpeg4", rate=25))
        settings = stream.codec_context
        settings.width, settings.height, settings.pix_fmt = 64, 64, "yuv420p"
        for source in (av.VideoFrame(64, 64, "yuv420p"), None):
            output.mux(stream.encode(source))

    with pytest.raises(InvalidInputError, match="no sound"):
        _ = AudioDecoder().decode(file.getvalue())


def test_file_without_samples_is_refused() -> None:
    file = io.BytesIO()
    with wave.open(file, "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))

    with pytest.raises(InvalidInputError, match="no sound"):
        _ = AudioDecoder().decode(file.getvalue())


def test_long_recording_is_refused() -> None:
    data = record("flac", "flac", seconds=3)

    assert isinstance(AudioDecoder(max_seconds=3).decode(data), np.ndarray)
    with pytest.raises(InvalidInputError, match="longer than 0.04 minutes"):
        _ = AudioDecoder(max_seconds=2.4).decode(data)
