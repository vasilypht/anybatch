"""Devices for presets that run on PyTorch: which one to use, and copies that do not wait for it.

PyTorch only queues the work of a GPU. An ordinary copy to or from it waits until
the queue is empty, so the thread that makes the copy cannot queue the next batch
meanwhile. With `ahead`, the copies here wait only for what they need. It
is off where it brought nothing; see :class:`PreparesOnGpu`.
"""

from collections.abc import Callable, Iterable, Sequence
from typing import ClassVar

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


class PreparesOnGpu:
    """Base of the presets that can prepare the next batch while a GPU computes.

    Attributes
    ----------
    ahead_by_default : ClassVar[bool]
        Whether to do it when the operator does not say. On an RTX 5060 Ti it
        gave 14% to 20% more requests per second for YOLO, nothing for ResNets
        from timm, and from 6% fewer to 6% more for texts: transformers waits
        for the GPU while a batch starts.
    """

    ahead_by_default: ClassVar[bool] = False
    _device: torch.device
    _ahead: bool = False

    def set_prepare_ahead(self, wanted: bool | None) -> bool:
        """Turn it on or off; see :class:`anybatch.model.PreparesAhead`.

        Parameters
        ----------
        wanted : bool | None
            What the operator chose, if anything.

        Returns
        -------
        bool
            Whether it is on.
        """
        self._ahead = self._device.type == "cuda" and (self.ahead_by_default if wanted is None else wanted)
        return self._ahead


def new_buffer(shape: tuple[int, ...], dtype: torch.dtype, *, ahead: bool) -> torch.Tensor:
    """Create a tensor on the CPU to fill and pass to :func:`upload`.

    Parameters
    ----------
    shape : tuple[int, ...]
        Its shape.
    dtype : torch.dtype
        Type of its values.
    ahead : bool
        Pin the memory, so that a GPU can read it without the CPU.

    Returns
    -------
    torch.Tensor
        The tensor, with arbitrary values.
    """
    return torch.empty(shape, dtype=dtype, pin_memory=ahead)


def upload(buffer: torch.Tensor, device: torch.device, *, ahead: bool) -> torch.Tensor:
    """Copy a buffer to the device.

    Parameters
    ----------
    buffer : torch.Tensor
        Tensor from :func:`new_buffer`. Do not change it afterwards: the copy
        may not have begun. Dropping it is fine, PyTorch keeps the memory.
    device : torch.device
        Where to copy it.
    ahead : bool
        Do not wait for the work queued there.

    Returns
    -------
    torch.Tensor
        The copy; `buffer` itself if the device is the CPU.
    """
    return buffer.to(device, non_blocking=ahead)


def upload_batch(
    items: Sequence[torch.Tensor], dtype: torch.dtype, device: torch.device, *, ahead: bool
) -> torch.Tensor:
    """Join tensors of one shape into a batch on the device; see :func:`upload`.

    Parameters
    ----------
    items : Sequence[torch.Tensor]
        Tensors on the CPU; at least one.
    dtype : torch.dtype
        Type of the batch.
    device : torch.device
        Where to put it.
    ahead : bool
        Do not wait for the work queued there.

    Returns
    -------
    torch.Tensor
        The batch, ``(items, ...)``.
    """
    buffer = new_buffer((len(items), *items[0].shape), dtype, ahead=ahead)
    for row, item in zip(buffer, items, strict=True):
        _ = row.copy_(item)
    return upload(buffer, device, ahead=ahead)


def channels_last(images: torch.Tensor) -> torch.Tensor:
    """Lay out images in memory the way convolutions are fastest.

    On an RTX 5060 Ti with 16-bit floats, a batch of 16 images took 20% less
    time for ``resnet18`` and ``yolo11n.pt`` and 32% less for ``resnet50``; on 4
    CPU cores it was 13% to 41% less. The weights of the network need the same
    layout: ``network.to(memory_format=torch.channels_last)``.

    Parameters
    ----------
    images : torch.Tensor
        ``(images, channels, height, width)``.

    Returns
    -------
    torch.Tensor
        The same images, with the channels of a pixel next to each other.
    """
    return images.contiguous(memory_format=torch.channels_last)


def finish_later[Out](
    results: tuple[torch.Tensor, ...], finish: Callable[..., Iterable[Out]], *, ahead: bool
) -> Iterable[Out] | Deferred[Out]:
    """Copy results to the CPU and convert them.

    Parameters
    ----------
    results : tuple[torch.Tensor, ...]
        What the network computes for a batch; may not be ready yet.
    finish : Callable[..., Iterable[Out]]
        Takes the results on the CPU and returns one output per item. It must
        not use the GPU.
    ahead : bool
        Leave the wait for later, so that the next batch can start. Only for
        results on a GPU.

    Returns
    -------
    Iterable[Out] | Deferred[Out]
        The outputs, for a batched method to return.
    """
    if not ahead:
        return finish(*(result.cpu() for result in results))
    # Queued now, in front of the next batch. The memory is pinned by PyTorch.
    copies = [result.to("cpu", non_blocking=True) for result in results]
    copied = torch.cuda.Event()
    copied.record(torch.cuda.current_stream(results[0].device))

    def wait() -> Iterable[Out]:
        copied.synchronize()
        return finish(*copies)

    return Deferred(wait)
