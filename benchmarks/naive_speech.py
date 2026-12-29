"""The usual way to serve speech recognition: call onnx-asr for each recording.

The baseline of ``compare.py speech``. It is not in ``naive.py``, because the
type of its input needs the packages of the preset.
"""

from typing import override

import numpy as np
import onnx_asr

import anybatch as ab
from anybatch.presets.audio import SAMPLE_RATE, Audio
from anybatch.presets.onnx_session import pick_gpu


class NaiveSpeech(ab.Model[Audio]):
    """Calls ``recognize`` of onnx-asr on one recording at a time.

    Parameters
    ----------
    weights : str
        Name of the model in onnx-asr.
    device : str
        ``"cpu"`` or a CUDA device.
    """

    task = "transcribe"

    def __init__(self, weights: str, device: str) -> None:
        self._weights: str = weights
        self._device: str = device

    @override
    def load(self) -> None:
        """Load the networks."""
        gpu = pick_gpu(self._device)
        providers: list[str | tuple[str, dict[str, object]]] = ["CPUExecutionProvider"]
        if gpu is not None:
            providers = [("CUDAExecutionProvider", {"device_id": gpu}), *providers]
        # The same pauses as in the preset, so that both read the same clips.
        self._model = (
            onnx_asr.load_model(self._weights, providers=providers)
            .with_timestamps()
            .with_vad(onnx_asr.load_vad("silero", providers=["CPUExecutionProvider"]), min_silence_duration_ms=500)
        )
        _ = self.forward.direct([np.zeros(SAMPLE_RATE, dtype=np.float32)])

    @ab.batched(max_batch_size=1, max_wait_ms=0)
    def forward(self, recordings: list[Audio]) -> list[dict[str, object]]:
        """Transcribe one recording.

        Parameters
        ----------
        recordings : list[Audio]
            Samples of a single recording.

        Returns
        -------
        list[dict[str, object]]
            Its phrases.
        """
        segments = self._model.recognize(recordings[0])
        return [{"segments": [{"start": part.start, "end": part.end, "text": part.text} for part in segments]}]
