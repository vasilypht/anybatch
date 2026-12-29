"""Models on other anybatch servers, to call from a model of your own.

A model that only connects others needs no GPU, and each of the others can
have as many replicas as it needs::

                      ┌─> self.find(photo) ──> http://yolo:8000
    run(photo) ───────┤
                      └─> self.read.map(crops) ──> http://ocr:8000

There is a function for each task, named like the methods of the client. Create
the models in ``__init__``, so that their addresses are options of the server.
It needs the extra ``remote``.
"""

import asyncio
import importlib
import io
import time
from collections import defaultdict
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from types import ModuleType
from typing import TYPE_CHECKING, Any, cast, overload

import numpy as np
from PIL import Image as PilImage

from anybatch.context import RemoteTiming, current_request
from anybatch.errors import ModelUnavailableError, OverloadedError, RequestTimeoutError, StageError
from anybatch.inputs import Crop, DecodedFile

if TYPE_CHECKING:  # An optional extra: only models that call others need it.
    from anybatch_client import (
        AsyncClient,
        ClassifyResult,
        DetectResult,
        EmbeddingsResult,
        NerResult,
        OcrResult,
        PredictResult,
        Result,
        SegmentResult,
    )

# 502: a load balancer without a working replica.
_UNAVAILABLE_STATUSES = frozenset({502, 503})
_TIMEOUT_STATUS = 504
# Writing pixels as PNG and reading them again takes about 6 times longer than
# reading as many from a JPEG file, measured on photos of 1 and 12 megapixels.
_PNG_COST = 6
# More parts of an image go into several requests, for several replicas. Also
# well below the number of inputs a server takes by default.
_LARGEST_REQUEST = 64


class RemoteModel[ResultT]:
    """A model on another server: ``self.find`` in the examples.

    The engine opens the connections when it starts and closes them when it
    stops. Until then, in ``__init__`` and ``load``, the model cannot be called.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    task : str
        Task of the model.
    result_type : str | type[Any]
        Class of the results, or its name in ``anybatch_client``.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests at a time, over all requests to this model; the others
        wait here.

    Raises
    ------
    ImportError
        If the client is not installed.
    ValueError
        If `max_concurrency` is less than 1.
    """  # noqa: DOC502  (some are raised by helpers)

    def __init__(
        self, url: str, task: str, result_type: str | type[Any], *, api_key: str | None, max_concurrency: int
    ) -> None:
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be at least 1, got {max_concurrency}.")
        self._library: ModuleType = _import_client()
        self._url: str = url
        self._task: str = task
        self._result_type: type[Any] = (
            getattr(self._library, result_type) if isinstance(result_type, str) else result_type
        )
        self._api_key: str | None = api_key
        self._slots: asyncio.Semaphore = asyncio.Semaphore(max_concurrency)
        self._name: str = task
        self._client: AsyncClient | None = None

    async def __call__(self, item: object, /, **params: object) -> ResultT:
        """Send one input; its server batches it with those of others.

        Parameters
        ----------
        item : object
            The input: an image as ``ab.ImageFile``, a part of it from
            ``photo.crop(box)``, or an array; a text; or a row.
        **params : object
            Parameters of the remote model.

        Returns
        -------
        ResultT
            The same result as from ``anybatch_client``.
        """
        return (await self.map([item], **params))[0]

    async def map(self, items: Iterable[object], /, **params: object) -> list[ResultT]:
        """Send several inputs at the same time.

        Each is a request of its own, so that a load balancer can spread them
        over the replicas. Only parts of one image go together, up to 64 in a
        request: the server gets the original file with the boxes, and decodes
        it once. If the parts are a small share of the image, they are cut out
        here and sent as PNG, which is then faster. The results are the same.

        Parameters
        ----------
        items : Iterable[object]
            The inputs; may be empty.
        **params : object
            Parameters of the remote model, shared by all inputs.

        Returns
        -------
        list[ResultT]
            Results in the order of `items`. Coordinates in the result of a
            part count from its own corner. If one input fails, the others are
            cancelled.
        """
        inputs = list(items)
        groups = _group(inputs)
        tasks = [
            asyncio.create_task(self._send([inputs[index] for index in group], params, as_regions=as_regions))
            for group, as_regions in groups
        ]
        try:
            answers = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                _ = task.cancel()  # False only for a finished task.
            _ = await asyncio.gather(*tasks, return_exceptions=True)  # Nothing outlives the request.
        results: dict[int, ResultT] = {}
        for (group, _), answer in zip(groups, answers, strict=True):
            results.update(zip(group, answer, strict=True))
        return [results[index] for index in range(len(inputs))]

    def open(self, name: str) -> None:
        """Prepare the connections; nothing is sent yet. Called by the engine.

        Parameters
        ----------
        name : str
            Attribute of the model that calls this one, for error messages and
            timings.
        """
        self._name = name
        self._client = self._library.AsyncClient(self._url, api_key=self._api_key)

    async def close(self) -> None:
        """Close the connections. Called by the engine."""
        client, self._client = self._client, None
        if client is not None:
            await client.close()

    async def _send(self, group: Sequence[object], params: Mapping[str, object], *, as_regions: bool) -> list[ResultT]:
        """Send one request and note its time.

        Parameters
        ----------
        group : Sequence[object]
            One input, or parts of one image that has its file.
        params : Mapping[str, object]
            Parameters of the remote model.
        as_regions : bool
            Whether to send the file of the image with the boxes of the parts.

        Returns
        -------
        list[ResultT]
            Results in order.

        Raises
        ------
        RuntimeError
            If the model that calls this one is not run by an engine.
        """
        client = self._client
        if client is None:
            raise RuntimeError(
                f"The remote model {self._name!r} can be called only while an anybatch.Engine runs the model"
                + " that has it as an attribute, self.name = anybatch.remote...."
            )
        request = current_request.get()
        timing = RemoteTiming()
        if request is not None:
            request.has_reached_model = True
            timing = request.remotes.setdefault(self._name, timing)
        timing.begin(time.monotonic())
        try:
            async with self._slots:
                with self._translate_errors():
                    if not as_regions:
                        content = await _as_input(group[0])
                        return [await client.infer(self._task, content, result_type=self._result_type, **params)]
                    crops = cast(Sequence[Crop], group)
                    return cast(
                        list[ResultT],
                        await client.infer_regions(
                            self._task,
                            cast(bytes, crops[0].photo.data),
                            [crop.box for crop in crops],
                            result_type=self._result_type,
                            **params,
                        ),
                    )
        finally:
            timing.end(time.monotonic())

    @contextmanager
    def _translate_errors(self) -> Generator[None]:
        """Turn errors of the client into those of the engine.

        Yields
        ------
        None
            Nothing.

        Raises
        ------
        OverloadedError
            If the queue of the server stayed full through all retries.
        RequestTimeoutError
            If it did not answer in time.
        ModelUnavailableError
            If it cannot be reached or is stopping.
        StageError
            If it failed, or refused the input.
        """
        library = self._library
        try:
            yield
        except library.OverloadedError as exc:
            raise OverloadedError(f"The model behind {self._name!r} is overloaded; retry later.") from exc
        except library.APITimeoutError as exc:
            raise RequestTimeoutError(f"The model behind {self._name!r} did not answer in time.") from exc
        except library.APIConnectionError as exc:
            raise ModelUnavailableError(f"The model behind {self._name!r} is unavailable; retry later.") from exc
        except library.ServerError as exc:
            if exc.status in _UNAVAILABLE_STATUSES:
                raise ModelUnavailableError(f"The model behind {self._name!r} is unavailable; retry later.") from exc
            if exc.status == _TIMEOUT_STATUS:
                raise RequestTimeoutError(f"The model behind {self._name!r} did not answer in time.") from exc
            raise StageError(self._name, str(exc)) from exc
        except library.ClientError as exc:
            raise StageError(self._name, str(exc)) from exc


def detect(url: str, *, api_key: str | None = None, max_concurrency: int = 64) -> "RemoteModel[DetectResult]":
    """Use a model that finds objects, on another server.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests to it at a time; the others wait here.

    Returns
    -------
    RemoteModel[DetectResult]
        Assign it to an attribute of your model in ``__init__``.

    Examples
    --------
    ::

        class ReadTags(ab.Model):
            task = "read-tags"

            def __init__(self, yolo: str, ocr: str) -> None:
                self.find = ab.remote.detect(yolo)
                self.read = ab.remote.ocr(ocr)

            async def run(self, photo: ab.ImageFile, params: ab.Params) -> list[str]:
                found = await self.find(photo, conf=0.4)
                texts = await self.read.map(photo.crop(tag.box) for tag in found.detections)
                return [text.text for text in texts]

    The addresses are options: ``anybatch serve tags.py --yolo http://yolo:8000 --ocr http://ocr:8000``.
    """
    return RemoteModel(url, "detect", "DetectResult", api_key=api_key, max_concurrency=max_concurrency)


def segment(url: str, *, api_key: str | None = None, max_concurrency: int = 64) -> "RemoteModel[SegmentResult]":
    """Use a model that finds objects and their outlines, on another server.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests to it at a time; the others wait here.

    Returns
    -------
    RemoteModel[SegmentResult]
        Assign it to an attribute of your model in ``__init__``.
    """
    return RemoteModel(url, "segment", "SegmentResult", api_key=api_key, max_concurrency=max_concurrency)


def ocr(url: str, *, api_key: str | None = None, max_concurrency: int = 64) -> "RemoteModel[OcrResult]":
    """Use a model that reads text, on another server.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests to it at a time; the others wait here.

    Returns
    -------
    RemoteModel[OcrResult]
        Assign it to an attribute of your model in ``__init__``.
    """
    return RemoteModel(url, "ocr", "OcrResult", api_key=api_key, max_concurrency=max_concurrency)


def classify(url: str, *, api_key: str | None = None, max_concurrency: int = 64) -> "RemoteModel[ClassifyResult]":
    """Use a model that classifies images, texts, or rows, on another server.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests to it at a time; the others wait here.

    Returns
    -------
    RemoteModel[ClassifyResult]
        Assign it to an attribute of your model in ``__init__``.
    """
    return RemoteModel(url, "classify", "ClassifyResult", api_key=api_key, max_concurrency=max_concurrency)


def embeddings(url: str, *, api_key: str | None = None, max_concurrency: int = 64) -> "RemoteModel[EmbeddingsResult]":
    """Use a model that turns texts into vectors, on another server.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests to it at a time; the others wait here.

    Returns
    -------
    RemoteModel[EmbeddingsResult]
        Assign it to an attribute of your model in ``__init__``.
    """
    return RemoteModel(url, "embeddings", "EmbeddingsResult", api_key=api_key, max_concurrency=max_concurrency)


def ner(url: str, *, api_key: str | None = None, max_concurrency: int = 64) -> "RemoteModel[NerResult]":
    """Use a model that finds names in texts, on another server.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests to it at a time; the others wait here.

    Returns
    -------
    RemoteModel[NerResult]
        Assign it to an attribute of your model in ``__init__``.
    """
    return RemoteModel(url, "ner", "NerResult", api_key=api_key, max_concurrency=max_concurrency)


def predict(url: str, *, api_key: str | None = None, max_concurrency: int = 64) -> "RemoteModel[PredictResult]":
    """Use a model that takes rows of a table, on another server.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests to it at a time; the others wait here.

    Returns
    -------
    RemoteModel[PredictResult]
        Assign it to an attribute of your model in ``__init__``.
    """
    return RemoteModel(url, "predict", "PredictResult", api_key=api_key, max_concurrency=max_concurrency)


@overload
def infer(
    url: str, task: str, *, result_type: None = None, api_key: str | None = None, max_concurrency: int = 64
) -> "RemoteModel[Result]": ...


@overload
def infer[ResultT](
    url: str, task: str, *, result_type: type[ResultT], api_key: str | None = None, max_concurrency: int = 64
) -> RemoteModel[ResultT]: ...


def infer(
    url: str,
    task: str,
    *,
    result_type: type[Any] | None = None,
    api_key: str | None = None,
    max_concurrency: int = 64,
) -> RemoteModel[Any]:
    """Use a model with a task of its own, on another server.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    task : str
        Task of the model, such as ``depth``.
    result_type : type[Any] | None
        Subclass of ``anybatch_client.Result`` with the fields the model
        returns. Without it, any fields are accepted.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests to it at a time; the others wait here.

    Returns
    -------
    RemoteModel[Any]
        Assign it to an attribute of your model in ``__init__``.
    """
    return RemoteModel(url, task, result_type or "Result", api_key=api_key, max_concurrency=max_concurrency)


def connect(model: object) -> list[RemoteModel[object]]:
    """Open the connections of a model; nothing is sent yet.

    Parameters
    ----------
    model : object
        The model, loaded.

    Returns
    -------
    list[RemoteModel[object]]
        Remote models in its attributes; empty if it calls no others.

    Raises
    ------
    TypeError
        If one is an attribute of the class.
    """
    for name in dir(type(model)):
        if isinstance(getattr(type(model), name, None), RemoteModel):
            # Instances would share its connections, and one engine would
            # close those of another.
            raise TypeError(f"Create {name!r} in __init__ of {type(model).__name__}, not in the class.")
    found: list[RemoteModel[object]] = []
    for name, value in getattr(model, "__dict__", {}).items():
        if isinstance(value, RemoteModel):
            value.open(name)
            found.append(value)
    return found


def _import_client() -> ModuleType:
    """Import the client.

    Returns
    -------
    ModuleType
        ``anybatch_client``.

    Raises
    ------
    ImportError
        If it is not installed, or is too old to send parts of an image.
    """
    try:
        library = importlib.import_module("anybatch_client")
    except ImportError as exc:
        raise ImportError('anybatch.remote needs the client: pip install "anybatch[remote]"') from exc
    if not hasattr(library.AsyncClient, "infer_regions"):
        raise ImportError("anybatch.remote needs a newer client: pip install --upgrade anybatch-client")
    return library


def _group(inputs: Sequence[object]) -> list[tuple[list[int], bool]]:
    """Decide which inputs go into one request.

    Parameters
    ----------
    inputs : Sequence[object]
        All inputs.

    Returns
    -------
    list[tuple[list[int], bool]]
        For each request, the positions of its inputs, and whether they are
        parts of an image to send as its file with their boxes.
    """
    groups: list[tuple[list[int], bool]] = []
    crops: defaultdict[int, list[tuple[int, Crop]]] = defaultdict(list)
    for index, item in enumerate(inputs):
        if isinstance(item, Crop) and item.photo.data is not None:
            crops[id(item.photo)].append((index, item))
        else:
            groups.append(([index], False))
    for parts in crops.values():
        indices = [index for index, _ in parts]
        height, width = parts[0][1].photo.pixels.shape[:2]
        if _PNG_COST * sum(crop.area for _, crop in parts) < height * width:
            groups += [([index], False) for index in indices]
        else:
            starts = range(0, len(indices), _LARGEST_REQUEST)
            groups += [(indices[start : start + _LARGEST_REQUEST], True) for start in starts]
    return groups


async def _as_input(item: object) -> object:
    """Turn an image into a file, which is what servers take.

    Parameters
    ----------
    item : object
        Any input.

    Returns
    -------
    object
        The original file if there is one, PNG for pixels, and other values
        as they are.
    """
    if isinstance(item, DecodedFile):
        return item.data if item.data is not None else await asyncio.to_thread(_encode, item.pixels)
    if isinstance(item, Crop):
        return await asyncio.to_thread(lambda: _encode(item.pixels))
    if isinstance(item, np.ndarray) and item.dtype == np.uint8 and item.ndim == 3:
        return await asyncio.to_thread(_encode, item)
    return item


def _encode(pixels: np.ndarray) -> bytes:
    """Write pixels as PNG: JPEG would change them, and with them the results.

    Parameters
    ----------
    pixels : np.ndarray
        RGB image.

    Returns
    -------
    bytes
        The file.
    """
    file = io.BytesIO()
    # Level 1 is several times faster than the default and a little larger.
    PilImage.fromarray(pixels).save(file, "PNG", compress_level=1)
    return file.getvalue()
