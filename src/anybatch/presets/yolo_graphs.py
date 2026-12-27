"""CUDA graphs of YOLO networks: the option ``--cuda-graphs`` for detection and segmentation.

A small network spends most of a batch starting its operations from Python, one
by one. A CUDA graph records them once and starts them together. A graph is for
one shape of a batch, so they are recorded for photos of the usual proportions,
in batches of every size::

    5 photos of 640x480 ──> graph (5, 480, 640)
    1 panorama          ──> no such shape ──> the usual network

Batches are not padded, unlike those of texts. More pixels around a photo change
its boxes, and an empty image takes a convolution as long as a full one.

One compilation of ``torch.compile`` for all shapes, as in the presets for texts,
was slower here on an RTX
5060 Ti: 15.9 ms for 16 images and ``yolo11n.pt``, against 9.5 ms with these
graphs, and compiling took a minute. A compilation for one fixed shape was faster,
5.7 ms, but takes 4 to 9 seconds, and there are over a hundred shapes here.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import cast

import torch
from ultralytics.nn.tasks import BaseModel

type Rows = tuple[torch.Tensor, torch.Tensor | None]

# Batches of up to this many images have a graph; as many as the preset puts
# into one by default.
_MAX_IMAGES = 16
# Tensors that the head of a network computes once for a shape and keeps.
_KEPT_BY_HEAD = ("anchors", "strides")


@dataclass(frozen=True, slots=True)
class _Graph:
    """A recorded batch.

    Attributes
    ----------
    recorded : torch.cuda.CUDAGraph
        Operations of the network, tied to the memory of the tensors below.
    pixels : torch.Tensor
        Where the graph reads the images.
    rows : Rows
        Where it writes the results.
    kept : tuple[object, ...]
        What the operations read besides. Only here to stay in memory: the head
        drops these tensors when another shape comes, and the graph would then
        read whatever is there next.
    """

    recorded: torch.cuda.CUDAGraph
    pixels: torch.Tensor
    rows: Rows
    kept: tuple[object, ...]


class YoloGraphs:
    """CUDA graphs of a network for batches of a few shapes.

    Parameters
    ----------
    network : BaseModel
        Network of ultralytics on a GPU.
    compute : Callable[[torch.Tensor], Rows]
        Runs `network` and what follows it on ``uint8`` pixels, ``(images, 3,
        height, width)``. Must not wait for the GPU.
    device : torch.device
        Where the network is.
    """

    def __init__(self, network: BaseModel, compute: Callable[[torch.Tensor], Rows], device: torch.device) -> None:
        self._head: torch.nn.Module = cast(torch.nn.Sequential, network.model)[-1]
        self._compute: Callable[[torch.Tensor], Rows] = compute
        self._device: torch.device = device
        self._graphs: dict[tuple[int, ...], _Graph] = {}

    def record(self, sizes: Iterable[tuple[int, int]]) -> None:
        """Record the graphs for images of these sizes, in batches of 1 to 16.

        Parameters
        ----------
        sizes : Iterable[tuple[int, int]]
            Heights and widths; repeated ones count once.
        """
        # One pool for all: only one graph runs at a time, and its results are
        # copied before the next one starts.
        pool = torch.cuda.graph_pool_handle()
        with torch.inference_mode():
            # The largest first, so that the smaller ones reuse its memory.
            for height, width in sorted(set(sizes), key=lambda size: -size[0] * size[1]):
                for images in range(_MAX_IMAGES, 0, -1):
                    pixels = torch.zeros((images, 3, height, width), dtype=torch.uint8, device=self._device)
                    # The head computes its anchors in the first run of a shape,
                    # partly on the CPU, which a graph cannot record.
                    _ = self._compute(pixels)
                    recorded = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(recorded, pool=pool):
                        rows = self._compute(pixels)
                    kept = tuple(getattr(self._head, name, None) for name in _KEPT_BY_HEAD)
                    self._graphs[tuple(pixels.shape)] = _Graph(recorded, pixels, rows, kept)

    def run(self, pixels: torch.Tensor) -> Rows | None:
        """Run the network on a batch, if there is a graph for its shape.

        Parameters
        ----------
        pixels : torch.Tensor
            ``(images, 3, height, width)`` of type ``uint8``, on the GPU.

        Returns
        -------
        Rows | None
            What `compute` returns, or ``None`` for another shape. The next
            call overwrites the tensors, so queue their copy before that.
        """
        graph = self._graphs.get(tuple(pixels.shape))
        if graph is None:
            return None
        _ = graph.pixels.copy_(pixels)
        graph.recorded.replay()
        return graph.rows
