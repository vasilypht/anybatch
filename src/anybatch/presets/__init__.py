"""Ready-made models: names and where they live.

This module stays light. A preset is imported only when it is served, because
it pulls in its runtime, which comes with an optional extra::

    pip install "anybatch[yolo]"
"""

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import cast

from anybatch.errors import AnyBatchError
from anybatch.model import Model

# ONNX Runtime sends telemetry to Microsoft unless this is set before its first
# import. This module is imported before any model, also one of the user's own.
# ORT_DISABLE_TELEMETRY=0 turns it on again.
_ = os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")


class PresetError(AnyBatchError):
    """A preset cannot be used: its packages are missing or its weights do not fit."""


@dataclass(frozen=True, slots=True)
class Preset:
    """A model that can be served by name.

    Attributes
    ----------
    name : str
        Name on the command line, also the name of the extra with its packages.
    module : str
        Module that defines ``create``, a function that builds the model. Its
        arguments are the options of the preset.
    """

    name: str
    module: str

    def factory(self) -> Callable[..., Model[object]]:
        """Import the preset.

        Returns
        -------
        Callable[..., Model[object]]
            Function that creates the model.

        Raises
        ------
        PresetError
            If its packages are not installed.
        """
        try:
            module = importlib.import_module(self.module)
        except ModuleNotFoundError as exc:
            raise PresetError(
                f"The preset {self.name!r} needs {exc.name}; run: pip install 'anybatch[{self.name}]'"
            ) from exc
        return cast(Callable[..., Model[object]], module.create)


PRESETS = {
    preset.name: preset
    for preset in (
        Preset("yolo", "anybatch.presets.yolo"),
        Preset("easyocr", "anybatch.presets.easyocr"),
        Preset("paddleocr", "anybatch.presets.paddleocr"),
        Preset("timm", "anybatch.presets.timm"),
        Preset("embeddings", "anybatch.presets.embeddings"),
        Preset("rerank", "anybatch.presets.rerank"),
        Preset("transformers", "anybatch.presets.transformers"),
        Preset("speech", "anybatch.presets.speech"),
        Preset("sklearn", "anybatch.presets.sklearn"),
        Preset("onnx", "anybatch.presets.onnx"),
    )
}

# Presets of files that do not exist yet or do not tell what they hold; see
# anybatch.detection.
PRESET_BY_SUFFIX = {
    ".pt": "yolo",
    ".onnx": "onnx",
    ".joblib": "sklearn",
    ".pkl": "sklearn",
    ".pickle": "sklearn",
}
