"""Speech to text with the GigaAM models, on ONNX Runtime.

::

    recording ── find speech ──> clips of up to 20 s ──> forward ── text, tokens with times
                 CPU pool        of all requests         model

The package ``onnx-asr`` runs the networks, and Silero VAD finds the speech.
Clips of all recordings in flight share batches, as lines of pages do in OCR.

A batch is padded to its longest clip. GigaAM v4 ignores the padding: 45 of 45
recordings gave exactly the same text and times in batches of 8 as alone. The
networks of GigaAM v3 look at it, and numbers in 8 bits are scaled by the whole
batch: 27 and 26 texts of 35 stayed the same. So those take one clip at a time
by default.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from typing import Annotated, cast, override

import numpy as np
import onnx_asr
import onnxruntime as ort
import structlog
from onnx_asr.model_specs import create_vad_resolver
from onnx_asr.utils import ModelLoadingError
from pydantic import Field

from anybatch.model import Model, Params, batched
from anybatch.presets import PresetError
from anybatch.presets.audio import SAMPLE_RATE, Audio, AudioDecoder, Waveform
from anybatch.presets.onnx_session import check_gpu, pick_gpu, warn_if_gpu_lost, with_batch_limit
from anybatch.presets.speech_networks import WholeSilero, can_decode_together, decode_together

_logger = structlog.get_logger(__name__)

# GigaAM takes up to 25 seconds.
_LONGEST_CLIP_SECONDS = 25
# By default onnx-asr cuts at 100 ms already. The model then ends a sentence at
# every breath: "Rainbow. Atmospheric. Optical phenomenon."
_MIN_PAUSE_MS = 500
_MODELS = tuple(
    f"gigaam-{version}-{kind}" for version in ("v4", "v3") for kind in ("e2e-ctc", "e2e-rnnt", "ctc", "rnnt")
)


class TranscribeParams(Params):
    """Parameters of a transcription request.

    Attributes
    ----------
    word_timestamps : bool
        Whether to add the start and the end of every word.
    """

    word_timestamps: bool = Field(False, description="Add the start and the end of every word.")


@dataclass(frozen=True, slots=True)
class _Reading:
    """What the network heard in a clip.

    Attributes
    ----------
    text : str
        The text; empty if there are no words.
    tokens : Sequence[str]
        Its parts. One that starts with a space starts a word.
    starts : Sequence[float]
        Start of each part, in seconds from the start of the clip.
    ends : Sequence[float]
        End of each part.
    """

    text: str
    tokens: Sequence[str]
    starts: Sequence[float]
    ends: Sequence[float]


def _length_group(clip: Waveform) -> int:
    """Group clips so that padding at most doubles one.

    Parameters
    ----------
    clip : Waveform
        Samples.

    Returns
    -------
    int
        The same for clips of 2 to 4 seconds, of 4 to 8, and so on.
    """
    return max(1, len(clip) // SAMPLE_RATE).bit_length()


class SpeechToText(Model[Audio, TranscribeParams]):
    """Speech recognition with timestamps.

    Parameters
    ----------
    weights : str
        Name of the model in onnx-asr.
    device : str
        ``"cpu"``, ``"cuda"``, ``"cuda:1"``, or ``"auto"``.
    model_dir : str | None
        Folder with the files of the network; ``None`` downloads them.
    vad_dir : str | None
        The same for the network that finds speech.
    quantization : str | None
        Variant of the files, such as ``"int8"``.
    max_clip_seconds : float
        Longest clip that the network gets.
    """

    task = "transcribe"

    def __init__(
        self,
        weights: str,
        *,
        device: str,
        model_dir: str | None,
        vad_dir: str | None,
        quantization: str | None,
        max_clip_seconds: float,
    ) -> None:
        self._weights: str = weights
        self._device: str = device
        self._model_dir: str | None = model_dir
        self._vad_dir: str | None = vad_dir
        self._quantization: str | None = quantization
        self._max_clip_seconds: float = max_clip_seconds

    @override
    def load(self) -> None:
        """Download the weights if needed and load the networks.

        Raises
        ------
        PresetError
            If files are missing, or the GPU that was asked for does not start.
        """
        folder = None if self._model_dir is None else Path(self._model_dir)
        if folder is not None and folder.is_dir() and not (folder / "config.json").is_file():
            # onnx-asr would silently prepare the sound as for GigaAM v2.
            raise PresetError(f"There is no config.json in {folder}; it comes with the model.")
        gpu = pick_gpu(self._device)
        providers: list[str | tuple[str, dict[str, object]]] = ["CPUExecutionProvider"]
        if gpu is not None:
            providers = [("CUDAExecutionProvider", {"device_id": gpu}), *providers]
        # It takes 32 ms of sound at a time: several threads would only wait for each other.
        single = ort.SessionOptions()
        single.intra_op_num_threads = 1
        single.inter_op_num_threads = 1
        try:
            network = onnx_asr.load_model(
                self._weights, self._model_dir, quantization=self._quantization, providers=providers
            )
            self._vad = onnx_asr.load_vad(
                "silero", self._vad_dir, sess_options=single, providers=["CPUExecutionProvider"]
            )
            vad_file = create_vad_resolver("silero", local_dir=self._vad_dir).resolve_model()["model"]
        except (ModelLoadingError, OSError) as exc:
            raise PresetError(f"Cannot load {self._weights}: {exc}") from exc
        try:
            self._vad.vad = WholeSilero(vad_file)
        except ValueError as exc:
            _logger.warning("speech_vad_is_slow", reason=str(exc))
        for part in vars(network.asr).values():
            if isinstance(part, ort.InferenceSession):
                check_gpu(part, self._device)
                warn_if_gpu_lost(part, self._device)
        if can_decode_together(network.asr):
            # The adapters of onnx-asr call this method of the model for each batch.
            setattr(network.asr, "_decoding", MethodType(decode_together, network.asr))  # noqa: B010 - private there.
        elif hasattr(network.asr, "_joiner"):
            _logger.warning("speech_decodes_one_by_one", hint="onnx-asr or the files of the model have changed")
        self._network = network.with_timestamps()
        _ = self.forward.direct([np.zeros(SAMPLE_RATE, dtype=np.float32)])

    @batched(max_batch_size=16, max_wait_ms=5, key=_length_group)
    def forward(self, clips: list[Waveform]) -> list[_Reading]:
        """Recognize clips.

        Parameters
        ----------
        clips : list[Waveform]
            Speech, each of up to `max_clip_seconds`.

        Returns
        -------
        list[_Reading]
            Text and times of each clip.
        """
        return [
            _Reading(result.text, result.tokens or (), result.timestamps or (), result.end_timestamps or ())
            for result in self._network.recognize(cast(list[str | Path | Waveform], clips))
        ]

    @override
    async def run(self, item: Audio, params: TranscribeParams) -> dict[str, object]:
        """Transcribe one recording.

        Parameters
        ----------
        item : Audio
            Samples of the recording.
        params : TranscribeParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            Full text, ``duration`` in seconds, and ``segments`` in the order
            of time.
        """
        spans = await self.offload(self._find_speech, item)
        clips = [item[round(start * SAMPLE_RATE) : round(end * SAMPLE_RATE)] for start, end in spans]
        segments: list[dict[str, object]] = []
        for (start, end), reading in zip(spans, await self.forward.map(clips), strict=True):
            text = reading.text.strip()
            if not text:
                continue
            segment: dict[str, object] = {"start": round(start, 2), "end": round(end, 2), "text": text}
            if params.word_timestamps:
                segment["words"] = _join_words(reading, start, end)
            segments.append(segment)
        return {
            "text": " ".join(str(segment["text"]) for segment in segments),
            "duration": round(len(item) / SAMPLE_RATE, 2),
            "segments": segments,
        }

    def _find_speech(self, samples: Waveform) -> list[tuple[float, float]]:
        """Cut a recording at its pauses.

        Runs in several threads at once: the network keeps no state between calls.

        Parameters
        ----------
        samples : Waveform
            The recording.

        Returns
        -------
        list[tuple[float, float]]
            Start and end of each clip in seconds; empty without speech.
        """
        # Speech without pauses is cut as well, at its longest breath or just anywhere: the limit always holds.
        speech = self._vad.process(samples).segment(
            max_speech_duration_s=self._max_clip_seconds, min_silence_duration_ms=_MIN_PAUSE_MS
        )
        return list(speech)


def _join_words(reading: _Reading, offset: float, limit: float) -> list[dict[str, object]]:
    """Put the tokens of a clip together into words.

    Punctuation belongs to the word before it and does not change its times.

    Parameters
    ----------
    reading : _Reading
        What was heard.
    offset : float
        Start of the clip in the recording, in seconds.
    limit : float
        Its end: the network works in steps of 40 ms and may pass it.

    Returns
    -------
    list[dict[str, object]]
        ``word``, ``start``, and ``end``, in seconds from the start of the
        recording.

    Examples
    --------
    >>> heard = _Reading("Да, я — тут", (" Да", ",", " я", " —", " т", "ут"), (0, 1, 2, 3, 4, 5), (1, 2, 3, 4, 5, 6))
    >>> [(word["word"], word["start"], word["end"]) for word in _join_words(heard, 10, 15.5)]
    [('Да,', 10, 11), ('я —', 12, 13), ('тут', 14, 15.5)]
    """
    words: list[dict[str, object]] = []
    text, start, end = "", 0.0, 0.0
    # The last space ends the last word.
    for token, begins, ends in [*zip(reading.tokens, reading.starts, reading.ends, strict=True), (" ", 0.0, 0.0)]:
        if token.startswith(" "):
            if any(char.isalnum() for char in text) or (text and not words):
                times = (round(min(offset + time, limit), 2) for time in (start, end))
                words.append(dict(zip(("word", "start", "end"), (text, *times), strict=True)))
            elif text:
                words[-1]["word"] = f"{words[-1]['word']} {text}"
            text = ""
        part = token.strip()
        if not part:
            continue
        is_sound = any(char.isalnum() for char in part)
        if not text or (is_sound and not any(char.isalnum() for char in text)):
            start, end = begins, ends
        elif is_sound:
            end = ends
        text += part
    return words


def create(
    weights: str = "gigaam-v4-e2e-ctc",
    *,
    device: str = "auto",
    model_dir: str | None = None,
    vad_dir: str | None = None,
    quantization: str | None = None,
    max_audio_minutes: float = 60,
    max_clip_seconds: float = 20,
) -> SpeechToText:
    """Create the preset.

    Parameters
    ----------
    weights : str
        ``"gigaam-v4-e2e-ctc"`` or another model: ``v3`` instead of ``v4``,
        ``rnnt`` instead of ``ctc`` for fewer mistakes at a lower speed, and
        without ``e2e`` for lowercase text without punctuation.
    device : str
        ``"cpu"``, ``"cuda"``, or ``"cuda:1"``; ``"auto"`` takes a GPU if ONNX
        Runtime can use one.
    model_dir : str | None
        Folder with the files of the model. If it does not exist, they are
        downloaded there; by default into the cache of Hugging Face.
    vad_dir : str | None
        The same for Silero VAD, which finds the speech.
    quantization : str | None
        ``"int8"`` for a file 4 times smaller, for the CPU. Changes the text a little.
    max_audio_minutes : float
        Longest recording to accept.
    max_clip_seconds : float
        Longest part of a recording to recognize at once, from 1 to 25. Less
        takes less memory, but cuts more sentences in the middle.

    Returns
    -------
    SpeechToText
        Model, not loaded.

    Raises
    ------
    PresetError
        If the model is not known, or an option does not fit.
    """
    if weights not in _MODELS:
        raise PresetError(f"Unknown speech model {weights!r}. Known: {', '.join(_MODELS)}.")
    if max_audio_minutes <= 0:
        raise PresetError("--max-audio-minutes must be positive.")
    if not 1 <= max_clip_seconds <= _LONGEST_CLIP_SECONDS:
        raise PresetError(f"--max-clip-seconds must be from 1 to {_LONGEST_CLIP_SECONDS}.")
    _ = pick_gpu(device)
    is_exact = weights.startswith("gigaam-v4") and quantization is None
    # The engine reads the type of the input from the class, and the type holds the limit.
    audio = Annotated[Waveform, AudioDecoder(max_seconds=max_audio_minutes * 60)]
    limited = type(SpeechToText.__name__, (SpeechToText,), {"input_type": audio, "__doc__": SpeechToText.__doc__})
    cls = with_batch_limit(cast(type[SpeechToText], limited), None if is_exact else 1)
    return cls(
        weights,
        device=device,
        model_dir=model_dir,
        vad_dir=vad_dir,
        quantization=quantization,
        max_clip_seconds=max_clip_seconds,
    )
