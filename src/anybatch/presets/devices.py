"""Choice of the device for presets that run on PyTorch."""

import torch


def resolve_device(name: str) -> torch.device:
    """Turn a device option into a PyTorch device.

    Parameters
    ----------
    name : str
        ``"auto"`` for the first GPU, or the CPU without one; otherwise a
        PyTorch name such as ``"cuda:1"``.

    Returns
    -------
    torch.device
        The device.

    Raises
    ------
    ValueError
        If a CUDA device is requested but not available. Falling back to the
        CPU would only show up as poor performance.
    """
    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
        raise ValueError(f"Device {name!r} is not available; PyTorch sees {torch.cuda.device_count()} GPUs.")
    return device
