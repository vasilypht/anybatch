"""Image classifiers from timm: any of its architectures, or your fine-tuned one.

::

    anybatch serve timm --weights resnet50.a1_in1k
    anybatch serve timm --weights resnet50 --checkpoint best.pth --labels cat,dog

Preprocessing follows the configuration that timm keeps with the weights: size,
crop, interpolation, mean, and deviation.
"""

import math
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import cast, override

import numpy as np
import numpy.typing as npt
import timm
import torch
from PIL import Image as PilImage
from timm.data.config import resolve_model_data_config
from timm.data.imagenet_info import ImageNetInfo, infer_imagenet_subset
from timm.data.transforms_factory import create_transform

from anybatch.inputs import Image
from anybatch.model import Deferred, Model, batched
from anybatch.presets import PresetError
from anybatch.presets.classification import ClassifyParams, describe_classes
from anybatch.presets.decoding import pick_margin
from anybatch.presets.devices import PreparesOnGpu, channels_last, finish_later, resolve_device, upload_batch


class TimmClassifier(PreparesOnGpu, Model[Image, ClassifyParams]):
    """Classifies images with a network from timm.

    Parameters
    ----------
    weights : str
        Name in timm, such as ``resnet50.a1_in1k``, ``hf-hub:user/model``, or
        ``local-dir:path`` for a folder.
    checkpoint : str | None
        File with the weights of a fine-tuned model. Nothing is downloaded
        then, and `weights` only names the architecture.
    labels : list[str] | None
        Names of the classes. Required with `checkpoint`.
    device : str
        PyTorch device, or ``"auto"``.
    half : bool
        Use 16-bit floats.
    decode_margin : float | None
        Decode large JPEG files at a reduced size that leaves at least this
        many times more pixels per side than the network takes. ``None`` for the full size.
    """

    task = "classify"
    ahead_by_default = True

    def __init__(
        self,
        weights: str,
        *,
        checkpoint: str | None,
        labels: list[str] | None,
        device: str,
        half: bool,
        decode_margin: float | None = None,
    ) -> None:
        self._weights: str = weights
        self._checkpoint: str | None = checkpoint
        self._labels: list[str] | None = labels
        self._device: torch.device = resolve_device(device)
        self._dtype: torch.dtype = torch.float16 if half else torch.float32
        self._decode_margin: float | None = decode_margin

    @override
    def load(self) -> None:
        """Build the network, load its weights, and run it once."""
        if self._checkpoint is None:
            network = timm.create_model(self._weights, pretrained=True)
        else:
            assert self._labels is not None, "create() checks it"
            # timm reads checkpoints with weights_only=True.
            network = timm.create_model(self._weights, num_classes=len(self._labels), checkpoint_path=self._checkpoint)
        self._network: torch.nn.Module = network.eval().to(self._device, self._dtype)
        _ = self._network.to(memory_format=torch.channels_last)
        self._names: list[str] = self._labels or _class_names(network)
        config = resolve_model_data_config(network)
        self._transform = cast(Callable[[PilImage.Image], torch.Tensor], create_transform(**config, is_training=False))
        size = cast(tuple[int, int, int], config["input_size"])
        # As timm does it: the image is shrunk to this size, and its middle is cut out.
        self._shrunk_side: int = math.floor(max(size[1:]) / cast(float, config["crop_pct"]))
        outputs = self.forward.direct([torch.zeros(size)])[0]
        if len(outputs) != len(self._names):
            raise PresetError(f"The model has {len(outputs)} classes, but there are {len(self._names)} labels.")

    def least_image_scale(self, height: int, width: int) -> float:
        """Tell to what scale an image is shrunk; see :class:`anybatch.model.ShrinksImages`.

        Parameters
        ----------
        height : int
            Height of the image.
        width : int
            Its width.

        Returns
        -------
        float
            The scale; 1 without ``decode_margin``.
        """
        return 1.0 if self._decode_margin is None else self._decode_margin * self._shrunk_side / min(height, width)

    @batched(max_batch_size=32, max_wait_ms=0)
    def forward(
        self, images: list[torch.Tensor]
    ) -> Iterable[npt.NDArray[np.float32]] | Deferred[npt.NDArray[np.float32]]:
        """Classify a batch.

        Parameters
        ----------
        images : list[torch.Tensor]
            Preprocessed images; all have the size of the network's input.

        Returns
        -------
        Iterable[npt.NDArray[np.float32]] | Deferred[npt.NDArray[np.float32]]
            Probability of every class for each image.
        """
        with torch.inference_mode():
            pixels = channels_last(upload_batch(images, self._dtype, self._device, ahead=self._ahead))
            return finish_later((self._network(pixels).float().softmax(1),), torch.Tensor.numpy, ahead=self._ahead)

    @override
    async def run(self, item: Image, params: ClassifyParams) -> dict[str, object]:
        """Classify one image.

        Parameters
        ----------
        item : Image
            RGB image.
        params : ClassifyParams
            Parameters of the request.

        Returns
        -------
        dict[str, object]
            The best class, and the runners-up under ``top``.
        """
        pixels = await self.offload(lambda: self._transform(PilImage.fromarray(item)))
        return describe_classes(await self.forward(pixels), self._names, params)


def create(
    weights: str,
    *,
    checkpoint: str | None = None,
    labels: list[str] | None = None,
    device: str = "auto",
    half: bool = False,
    fast_decode: bool = False,
    decode_margin: float | None = None,
) -> TimmClassifier:
    """Create the preset.

    Parameters
    ----------
    weights : str
        Name in timm, ``hf-hub:user/model``, or ``local-dir:path``.
    checkpoint : str | None
        File with fine-tuned weights.
    labels : list[str] | None
        Names of the classes, or a single path of a text file with one name
        per line.
    device : str
        PyTorch device; ``"auto"`` takes a GPU if there is one.
    half : bool
        Use 16-bit floats.
    fast_decode : bool
        Decode large JPEG files at a reduced size. Results change slightly.
    decode_margin : float | None
        With `fast_decode`, how many times more pixels per side to leave than
        the network takes. By default 2.

    Returns
    -------
    TimmClassifier
        Model, not loaded.

    Raises
    ------
    PresetError
        If timm has no such model, or a file is missing,
        or `decode_margin` does not fit.
    """
    margin = pick_margin(fast_decode, decode_margin)
    if ":" not in weights:
        # timm.is_model() ignores the part after the dot, which names the
        # weights; without weights to load, only the architecture matters.
        architecture = weights.partition(".")[0]
        known = timm.list_models(f"{architecture}*", pretrained=checkpoint is None)
        exact = [name for name in known if name == weights or name.partition(".")[0] == weights]
        if not exact and not (checkpoint is not None and timm.is_model(weights)):
            similar = ", ".join(known[:5]) or "none; see timm.list_models(pretrained=True)"
            raise PresetError(f"timm has no weights {weights!r}. Similar names: {similar}.")
    if labels is not None and len(labels) == 1 and labels[0].endswith(".txt"):
        labels = Path(labels[0]).read_text(encoding="utf-8").split("\n")
        labels = [label.strip() for label in labels if label.strip()]
    if checkpoint is not None:
        if labels is None:
            raise PresetError("A checkpoint does not name its classes; add --labels cat,dog or --labels names.txt.")
        if not Path(checkpoint).is_file():
            raise PresetError(f"There is no file {checkpoint}.")
    return TimmClassifier(weights, checkpoint=checkpoint, labels=labels, device=device, half=half, decode_margin=margin)


def _class_names(network: torch.nn.Module) -> list[str]:
    """Find the class names of pretrained weights.

    Parameters
    ----------
    network : torch.nn.Module
        Network created by timm.

    Returns
    -------
    list[str]
        Names from the weights' own configuration, else those of ImageNet if
        the number of classes fits, else the numbers of the classes.
    """
    config = cast(dict[str, object], network.pretrained_cfg)
    names = config.get("label_names")
    if isinstance(names, list | tuple) and names:
        return [str(name) for name in names]
    count = cast(int, network.num_classes)
    subset = infer_imagenet_subset(network)
    if subset:
        info = ImageNetInfo(subset)
        return [str(info.index_to_description(index)) for index in range(count)]
    return [str(index) for index in range(count)]
