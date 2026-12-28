"""Options of the presets that can decode large JPEG files at a reduced size."""

from anybatch.presets import PresetError

# How many times more pixels per side an image keeps than the network takes. On 128
# photos of 12 megapixels, mAP50 of yolo11m was 0.784 with the margin, as without
# --fast-decode, but 0.770 with a margin of 1. Scores of resnet50 changed by 0.02 with
# it and by 0.04 with a margin of 1.
DEFAULT_MARGIN = 2.0


def pick_margin(fast_decode: bool, decode_margin: float | None, *, default: float = DEFAULT_MARGIN) -> float | None:
    """Combine the options ``--fast-decode`` and ``--decode-margin``.

    Parameters
    ----------
    fast_decode : bool
        Whether to decode at a reduced size at all.
    decode_margin : float | None
        Margin the operator asked for.
    default : float
        Margin to use if they did not.

    Returns
    -------
    float | None
        The margin; ``None`` to decode at the full size.

    Raises
    ------
    PresetError
        If the margin is not positive, or is given without `fast_decode`.
    """
    if decode_margin is None:
        return default if fast_decode else None
    if not fast_decode:
        raise PresetError("--decode-margin has no effect without --fast-decode; add it.")
    if not decode_margin > 0:
        raise PresetError(f"--decode-margin must be positive, got {decode_margin:g}.")
    return decode_margin
