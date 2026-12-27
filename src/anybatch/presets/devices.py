"""Devices for presets that run on PyTorch: which one to use, and copies that do not wait for it.

PyTorch only queues the work of a GPU. An ordinary copy to or from it waits until
the queue is empty, so the thread that makes the copy cannot queue the next batch
meanwhile. The copies here wait only for what they need.
"""

from collections.abc import Callable, Iterable, Sequence

import torch

from anybatch.model import Deferred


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


def new_buffer(shape: tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Create a tensor on the CPU to fill and pass to :func:`upload`.

    Parameters
    ----------
    shape : tuple[int, ...]
        Its shape.
    dtype : torch.dtype
        Type of its values.
    device : torch.device
        Where it will be copied. A GPU reads pinned memory without the CPU.

    Returns
    -------
    torch.Tensor
        The tensor, with arbitrary values.
    """
    return torch.empty(shape, dtype=dtype, pin_memory=device.type == "cuda")


def upload(buffer: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Copy a buffer to the device without waiting for the work queued there.

    Parameters
    ----------
    buffer : torch.Tensor
        Tensor from :func:`new_buffer`. Do not change it afterwards: the copy
        may not have begun. Dropping it is fine, PyTorch keeps the memory.
    device : torch.device
        Where to copy it.

    Returns
    -------
    torch.Tensor
        The copy; `buffer` itself if the device is the CPU.
    """
    return buffer.to(device, non_blocking=device.type == "cuda")


def upload_batch(items: Sequence[torch.Tensor], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Join tensors of one shape into a batch on the device; see :func:`upload`.

    Parameters
    ----------
    items : Sequence[torch.Tensor]
        Tensors on the CPU; at least one.
    dtype : torch.dtype
        Type of the batch.
    device : torch.device
        Where to put it.

    Returns
    -------
    torch.Tensor
        The batch, ``(items, ...)``.
    """
    buffer = new_buffer((len(items), *items[0].shape), dtype, device)
    for row, item in zip(buffer, items, strict=True):
        _ = row.copy_(item)
    return upload(buffer, device)


def finish_later[Out](
    results: tuple[torch.Tensor, ...], finish: Callable[..., Iterable[Out]]
) -> Iterable[Out] | Deferred[Out]:
    """Copy results to the CPU and convert them, without holding up the next batch on a GPU.

    Parameters
    ----------
    results : tuple[torch.Tensor, ...]
        What the network computes for a batch; may not be ready yet.
    finish : Callable[..., Iterable[Out]]
        Takes the results on the CPU and returns one output per item. It must
        not use the GPU.

    Returns
    -------
    Iterable[Out] | Deferred[Out]
        The outputs, for a batched method to return. Not deferred unless the
        results are on a GPU: a CPU has computed them by now.
    """
    device = results[0].device
    if device.type != "cuda":
        return finish(*(result.cpu() for result in results))
    # Queued now, in front of the next batch. The memory is pinned by PyTorch.
    copies = [result.to("cpu", non_blocking=True) for result in results]
    copied = torch.cuda.Event()
    copied.record(torch.cuda.current_stream(device))

    def wait() -> Iterable[Out]:
        copied.synchronize()
        return finish(*copies)

    return Deferred(wait)
