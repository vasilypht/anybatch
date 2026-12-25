"""The usual way to serve these models: call the library for each request.

Baselines for ``compare.py``. They run on the same server and decode images the
same way, so a difference comes from batching and from the preset itself.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast, override

import anybatch as ab

if TYPE_CHECKING:
    # The libraries are imported in load(), so that each baseline needs only its own.
    import numpy as np
    import numpy.typing as npt
    from ultralytics.engine.results import Results


class NaiveYolo(ab.Model[ab.Image]):
    """Calls ``YOLO.predict`` on one image at a time.

    Parameters
    ----------
    weights : str
        Path of a ``.pt`` file.
    device : str
        PyTorch device.
    """

    task = "detect"

    def __init__(self, weights: str, device: str) -> None:
        self._weights: str = weights
        self._device: str = device

    @override
    def load(self) -> None:
        """Load the weights."""
        from ultralytics import YOLO

        self._yolo = YOLO(self._weights)

    @ab.batched(max_batch_size=1, max_wait_ms=0)
    def forward(self, images: list[ab.Image]) -> list[dict[str, object]]:
        """Detect objects in one image.

        Parameters
        ----------
        images : list[ab.Image]
            A single RGB image.

        Returns
        -------
        list[dict[str, object]]
            Scores and boxes.
        """
        # predict() takes arrays in BGR order.
        results = self._yolo.predict(images[0][..., ::-1], device=self._device, verbose=False)
        # Typed for every task and mode of ultralytics; for detection it is this.
        result = cast("Sequence[Results]", results)[0]
        assert result.boxes is not None
        return [{"scores": result.boxes.cpu().conf, "boxes": result.boxes.cpu().xyxy}]


class NaiveEasyOcr(ab.Model[ab.Image]):
    """Calls ``Reader.readtext`` on one page at a time.

    Parameters
    ----------
    langs : list[str]
        Language codes.
    device : str
        PyTorch device.
    batch_size : int
        Lines of the page that ``readtext`` recognizes together on a GPU.
    """

    task = "ocr"

    def __init__(self, langs: list[str], device: str, batch_size: int = 64) -> None:
        self._langs: list[str] = langs
        self._device: str = device
        self._batch_size: int = batch_size

    @override
    def load(self) -> None:
        """Load the weights."""
        import easyocr

        # `gpu` is annotated as bool but takes a device name as well.
        self._reader = easyocr.Reader(self._langs, gpu=cast(bool, self._device), verbose=False)

    @ab.batched(max_batch_size=1, max_wait_ms=0)
    def forward(self, images: list[ab.Image]) -> list[dict[str, object]]:
        """Read one page.

        Parameters
        ----------
        images : list[ab.Image]
            A single RGB image.

        Returns
        -------
        list[dict[str, object]]
            Lines of text.
        """
        lines = self._reader.readtext(images[0], batch_size=self._batch_size, detail=0)
        return [{"lines": list(lines)}]


class NaivePaddleOcr(ab.Model[ab.Image]):
    """Calls ``RapidOCR`` on one page at a time.

    Parameters
    ----------
    lang : str
        Language of the pages, as RapidOCR names it.
    device : str
        ``"cpu"`` or a CUDA device.
    """

    task = "ocr"

    def __init__(self, lang: str, device: str) -> None:
        self._lang: str = lang
        self._device: str = device

    @override
    def load(self) -> None:
        """Load the weights."""
        import onnxruntime
        from rapidocr import RapidOCR

        settings: dict[str, object] = {"Rec.lang_type": self._lang, "Global.log_level": "error"}
        if self._device != "cpu":
            settings["EngineConfig.onnxruntime.use_cuda"] = True
            settings["EngineConfig.onnxruntime.cuda_ep_cfg.device_id"] = int(self._device.partition(":")[2] or 0)
            # Without the libraries of CUDA it would silently run on the CPU.
            onnxruntime.preload_dlls()
        self._reader = RapidOCR(params=settings)

    @ab.batched(max_batch_size=1, max_wait_ms=0)
    def forward(self, images: list[ab.Image]) -> list[dict[str, object]]:
        """Read one page.

        Parameters
        ----------
        images : list[ab.Image]
            A single RGB image.

        Returns
        -------
        list[dict[str, object]]
            Lines of text.
        """
        # RapidOCR takes arrays in BGR order.
        result = self._reader(images[0][..., ::-1])
        return [{"lines": list(getattr(result, "txts", None) or ())}]


class NaiveEmbeddings(ab.Model[str]):
    """Calls ``SentenceTransformer.encode`` on one text at a time.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, or a folder.
    device : str
        PyTorch device.
    """

    task = "embeddings"

    def __init__(self, weights: str, device: str) -> None:
        self._weights: str = weights
        self._device: str = device

    @override
    def load(self) -> None:
        """Load the weights."""
        from sentence_transformers import SentenceTransformer

        self._network = SentenceTransformer(self._weights, device=self._device)

    @ab.batched(max_batch_size=1, max_wait_ms=0)
    def forward(self, texts: list[str]) -> list[dict[str, "npt.NDArray[np.float32]"]]:
        """Embed one text.

        Parameters
        ----------
        texts : list[str]
            A single text.

        Returns
        -------
        list[dict[str, npt.NDArray[np.float32]]]
            Its vector.
        """
        return [{"embedding": self._network.encode(texts[0], show_progress_bar=False)}]


class NaiveTransformers(ab.Model[str]):
    """Calls a pipeline of transformers on one text at a time.

    Parameters
    ----------
    weights : str
        Name on Hugging Face, or a folder.
    device : str
        PyTorch device.
    """

    task = "predict"

    def __init__(self, weights: str, device: str) -> None:
        self._weights: str = weights
        self._device: str = device

    @override
    def load(self) -> None:
        """Load the weights."""
        from transformers import AutoConfig, pipeline

        architecture = str((AutoConfig.from_pretrained(self._weights).architectures or [""])[0])
        if architecture.endswith("ForTokenClassification"):
            self._pipeline = pipeline(
                "token-classification", model=self._weights, device=self._device, aggregation_strategy="simple"
            )
        else:
            self._pipeline = pipeline("text-classification", model=self._weights, device=self._device, top_k=5)

    @ab.batched(max_batch_size=1, max_wait_ms=0)
    def forward(self, texts: list[str]) -> list[object]:
        """Label one text.

        Parameters
        ----------
        texts : list[str]
            A single text.

        Returns
        -------
        list[object]
            Its classes or entities.
        """
        return [self._pipeline(texts[0])]
