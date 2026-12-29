"""Options of the presets that ``anybatch tune`` turns on to see what they bring.

Only switches are here: a preset works with and without them, and what is best
depends on the machine. Options that decide what the network sees, such as
``--imgsz``, are a choice between speed and quality that no measurement of
speed can make; the report names them and leaves them alone.

This module imports no preset, because ``tune`` only starts servers.
"""

import importlib.util
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

_ON = ("true", "1", "yes", "on", "t", "y")


@dataclass(frozen=True, slots=True)
class Switch:
    """An option without a value, off unless somebody turns it on.

    Attributes
    ----------
    option : str
        As on the command line, such as ``"--half"``. ``"--no-packing"`` turns
        off what is on by default.
    changes_answers : bool
        Whether answers may differ visibly from those without it. Such options
        are tried after the others, so that there is also a recommendation
        without them.
    needs_gpu : bool
        Whether it does something only on an NVIDIA GPU, or is meant for one.
    package : str | None
        Module it needs that the extra of the preset does not install.
    extra : str | None
        Extra of anybatch with this module.
    least_photo_side : int | None
        For JPEG files: the longer side from which it can do anything.
    needs : str | None
        Another option without which it does nothing.
    replaces : Sequence[str]
        Options that cannot be on together with it.
    """

    option: str
    changes_answers: bool = False
    needs_gpu: bool = True
    package: str | None = None
    extra: str | None = None
    least_photo_side: int | None = None
    needs: str | None = None
    replaces: Sequence[str] = ()

    @property
    def name(self) -> str:
        """Name of the setting: ``"packing"`` for ``--no-packing``."""
        return _name(self.option)


_HALF = Switch("--half", changes_answers=True)
_TEXTS = (
    Switch("--compile"),
    _HALF,
    Switch("--no-packing", needs="--half"),
    Switch("--prepare-ahead"),
)


def _fast_decode(least_photo_side: int) -> Switch:
    """Describe ``--fast-decode`` for a preset.

    Parameters
    ----------
    least_photo_side : int
        Longer side from which a photo may be decoded at half its size.

    Returns
    -------
    Switch
        The option.
    """
    return Switch("--fast-decode", changes_answers=True, needs_gpu=False, least_photo_side=least_photo_side)


SWITCHES: Mapping[str, Sequence[Switch]] = {
    "yolo": (
        Switch("--cuda-graphs", replaces=("--tensorrt",)),
        _HALF,
        Switch("--tensorrt", changes_answers=True, package="tensorrt", extra="tensorrt", replaces=("--cuda-graphs",)),
        # Twice the size of a classifier, 224, and that twice. Detection starts
        # at 2560, but the file name does not tell the task.
        _fast_decode(896),
    ),
    "timm": (_HALF, _fast_decode(896)),
    "easyocr": (_HALF,),
    "paddleocr": (_fast_decode(4000),),
    "embeddings": _TEXTS,
    "rerank": _TEXTS,
    "transformers": _TEXTS,
}
"""Options to try, by preset, in the order to try them."""

CHOICES: Mapping[str, Mapping[str, str]] = {
    "yolo": {"--imgsz": "smaller is faster but misses small objects"},
    "easyocr": {"--canvas-size": "smaller is faster but misses small text"},
    "paddleocr": {"--size": "tiny is faster, medium reads better"},
}
"""Options of a preset that trade quality for speed, with a hint."""


def choose_switches(
    preset: str | None, given: Mapping[str, object], *, has_gpu: bool, photo_side: int
) -> tuple[list[Switch], dict[str, str]]:
    """Leave out what cannot help here.

    Parameters
    ----------
    preset : str | None
        Name of the preset; ``None`` for a model of the user's own.
    given : Mapping[str, object]
        Settings the operator has made, by name. They stay as they are.
    has_gpu : bool
        Whether the model runs on an NVIDIA GPU.
    photo_side : int
        Longer side of the largest JPEG file to send; 0 without one.

    Returns
    -------
    tuple[list[Switch], dict[str, str]]
        Options to try, and why the others are not tried.

    Examples
    --------
    >>> to_try, skipped = choose_switches("timm", {}, has_gpu=True, photo_side=640)
    >>> [switch.option for switch in to_try], skipped
    (['--half'], {'--fast-decode': 'the photos are small'})
    """
    to_try: list[Switch] = []
    skipped: dict[str, str] = {}
    for switch in SWITCHES.get(preset or "", ()):
        rival = next((option for option in switch.replaces if _is_on(given, option)), None)
        if switch.name in given:
            skipped[switch.option] = "set by you"
        elif rival is not None:
            skipped[switch.option] = f"does not go with {rival}, which you set"
        elif switch.needs_gpu and not has_gpu:
            skipped[switch.option] = "needs an NVIDIA GPU"
        elif switch.package is not None and importlib.util.find_spec(switch.package) is None:
            skipped[switch.option] = f"not installed: pip install 'anybatch[{switch.extra}]'"
        elif switch.least_photo_side is not None and photo_side < switch.least_photo_side:
            skipped[switch.option] = "the photos are small" if photo_side else "only for JPEG files"
        elif switch.needs is not None and _name(switch.needs) in given:
            if _is_on(given, switch.needs):
                to_try.append(replace(switch, needs=None))
            else:
                skipped[switch.option] = f"only matters with {switch.needs}"
        else:
            to_try.append(switch)
    return to_try, skipped


def _name(option: str) -> str:
    """Turn an option into the name of its setting.

    Parameters
    ----------
    option : str
        Such as ``"--no-packing"``.

    Returns
    -------
    str
        Such as ``"packing"``.
    """
    return option.removeprefix("--").removeprefix("no-").replace("-", "_")


def _is_on(given: Mapping[str, object], option: str) -> bool:
    """Tell whether the operator has turned an option on.

    Parameters
    ----------
    given : Mapping[str, object]
        Settings by name; text from a command line, or values from YAML.
    option : str
        The option.

    Returns
    -------
    bool
        ``False`` if it is off or not given.
    """
    return str(given.get(_name(option), False)).lower() in _ON
