"""Decoding of audio files for the presets that take sound.

PyAV brings FFmpeg along, so nothing has to be installed next to the package.
FFmpeg reads hundreds of formats, and some of them, such as playlists, make it
open other files and addresses. Clients are not trusted, so the format is
decided here, by the first bytes, and FFmpeg is told to use just that one.
"""

import io
from dataclasses import dataclass
from typing import Annotated, override

import av
import av.container
import numpy as np
import numpy.typing as npt

from anybatch.errors import InvalidInputError
from anybatch.inputs import InputDecoder, decode_base64

SAMPLE_RATE = 16_000
"""Samples per second of what :class:`AudioDecoder` returns."""

type Waveform = npt.NDArray[np.float32]


@dataclass(frozen=True, slots=True)
class AudioDecoder(InputDecoder):
    """Decodes a file into one channel of 16,000 samples per second.

    Reads WAV, MP3, AAC, FLAC, OGG (Vorbis, Opus), MP4 (M4A), and WebM. Of a
    video, the sound is taken. Several channels are mixed into one.

    Attributes
    ----------
    max_seconds : float
        Longer recordings are rejected. Decoding stops there: a file of a few
        megabytes can hold many hours of silence, and an hour takes 230 MB.
    """

    max_seconds: float = 3600

    @override
    def decode(self, raw: object) -> object:
        """Decode an audio file, or pass an array through.

        Parameters
        ----------
        raw : object
            File content as ``bytes``, a base64 string, or samples that are
            already as the model needs them.

        Returns
        -------
        object
            ``float32`` samples from -1 to 1.

        Raises
        ------
        InvalidInputError
            If it is not a readable recording, has no sound, or is too long.
        """
        if isinstance(raw, np.ndarray):
            return raw
        data = raw if isinstance(raw, bytes) else decode_base64(raw)
        name = _find_format(data)
        if name is None:
            raise InvalidInputError("The input is not audio in WAV, MP3, AAC, FLAC, OGG, MP4, or WebM.")
        try:
            samples = self._read(data, name)
        except InvalidInputError:
            raise
        except (av.FFmpegError, ValueError, EOFError) as exc:  # pyright: ignore[reportPrivateImportUsage]
            raise InvalidInputError("The input is not a readable audio file.") from exc
        if not samples.size:
            raise InvalidInputError("The file has no sound in it.")
        return samples

    def _read(self, data: bytes, name: str) -> Waveform:
        """Decode the first audio track.

        Parameters
        ----------
        data : bytes
            Content of the file.
        name : str
            Format, as FFmpeg calls it.

        Returns
        -------
        Waveform
            The samples; may be empty.

        Raises
        ------
        InvalidInputError
            If there is no such track, or it is too long.
        """
        limit = int(self.max_seconds * SAMPLE_RATE)
        parts: list[Waveform] = []
        count = 0
        # The empty list of protocols: whatever a file refers to stays closed.
        with av.open(io.BytesIO(data), format=name, options={"protocol_whitelist": ""}) as container:
            assert isinstance(container, av.container.InputContainer), "it was opened for reading"
            if not container.streams.audio:
                raise InvalidInputError("The file has no sound in it.")
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(container.streams.audio[0]):
                for part in resampler.resample(frame):
                    parts.append(part.to_ndarray()[0])
                    count += part.samples
                if count > limit:
                    raise InvalidInputError(f"The recording is longer than {self.max_seconds / 60:g} minutes.")
            # The resampler holds back the last few samples until it is told to stop.
            parts += [part.to_ndarray()[0] for part in resampler.resample(None)] if parts else []
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


# A recording: samples inside the model, files or base64 on the wire.
Audio = Annotated[Waveform, AudioDecoder()]


def _find_format(data: bytes) -> str | None:
    """Tell the format of a file by its first bytes.

    Parameters
    ----------
    data : bytes
        Content of the file.

    Returns
    -------
    str | None
        Name of a demuxer of FFmpeg; ``None`` for anything else.

    Examples
    --------
    >>> _find_format(b"OggS...")
    'ogg'
    >>> _find_format(b"#EXTM3U") is None
    True
    """
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "wav"
    if data[4:8] == b"ftyp":
        return "mp4"
    for magic, name in ((b"OggS", "ogg"), (b"fLaC", "flac"), (b"\x1a\x45\xdf\xa3", "matroska"), (b"ID3", "mp3")):
        if data.startswith(magic):
            return name
    # A frame of MPEG audio starts with 11 bits set; the two bits of the layer
    # are zero only in AAC.
    if len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0:
        return "mp3" if data[1] & 0x06 else "aac"
    return None
