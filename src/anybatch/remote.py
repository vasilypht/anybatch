"""Calling models on other anybatch servers: :func:`use`.

A model that only connects others needs no GPU, and each of the others can
have as many replicas as it needs::

                      ┌─> self.find(photo) ──> http://yolo:8000
    run(photo) ───────┤
                      └─> self.read.map(crops) ──> http://ocr:8000

Prototype: names may still change. It needs the extra ``remote``.
"""

import asyncio
import importlib
import io
import time
from collections.abc import Iterable, Mapping
from types import ModuleType
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, cast, overload

import numpy as np
from PIL import Image as PilImage

from anybatch.context import RemoteTiming, current_request
from anybatch.errors import ModelUnavailableError, OverloadedError, RequestTimeoutError, StageError
from anybatch.inputs import DecodedFile

if TYPE_CHECKING:  # An optional extra: only models with use() need it.
    from anybatch_client import (
        AsyncClient,
        ClassifyResult,
        DetectResult,
        EmbeddingsResult,
        NerResult,
        OcrResult,
        PredictResult,
        SegmentResult,
    )

# 502: a load balancer without a working replica.
_UNAVAILABLE_STATUSES = frozenset({502, 503})
_TIMEOUT_STATUS = 504
_RUNTIME_ATTRIBUTE = "_anybatch_runtime"


class RemoteRuntime(Protocol):
    """What the engine provides to a model that calls others."""

    def remote(self, name: str) -> "RemoteConnection":
        """Return an open connection.

        Parameters
        ----------
        name : str
            Attribute of the model.

        Returns
        -------
        RemoteConnection
            Connection to the server.
        """
        ...


class RemoteConnection:
    """Requests of one engine to one server.

    Parameters
    ----------
    name : str
        Attribute of the model, for error messages.
    options : RemoteMethod[Any]
        Address and limits.
    """

    def __init__(self, name: str, options: "RemoteMethod[Any]") -> None:
        self._name: str = name
        self._task: str | None = options.task
        self._library: ModuleType = _import_client()
        self._client: AsyncClient = self._library.AsyncClient(options.url, api_key=options.api_key)
        self._slots: asyncio.Semaphore = asyncio.Semaphore(options.max_concurrency)

    async def call(self, item: object, params: Mapping[str, object]) -> object:
        """Send one input.

        Parameters
        ----------
        item : object
            The input; an image as an array or an ``ImageFile``.
        params : Mapping[str, object]
            Parameters of the remote model.

        Returns
        -------
        object
            Its result.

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
        async with self._slots:
            try:
                if self._task is None:
                    self._task = (await self._client.models())[0].task
                kind = _RESULT_TYPES.get(self._task)
                return await self._client.infer(
                    self._task,
                    await _as_input(item),
                    result_type=getattr(library, kind) if kind else library.Result,
                    **params,
                )
            except library.OverloadedError as exc:
                raise OverloadedError(f"The model behind {self._name!r} is overloaded; retry later.") from exc
            except library.APITimeoutError as exc:
                raise RequestTimeoutError(f"The model behind {self._name!r} did not answer in time.") from exc
            except library.APIConnectionError as exc:
                raise ModelUnavailableError(f"The model behind {self._name!r} is unavailable; retry later.") from exc
            except library.ServerError as exc:
                if exc.status in _UNAVAILABLE_STATUSES:
                    raise ModelUnavailableError(
                        f"The model behind {self._name!r} is unavailable; retry later."
                    ) from exc
                if exc.status == _TIMEOUT_STATUS:
                    raise RequestTimeoutError(f"The model behind {self._name!r} did not answer in time.") from exc
                raise StageError(self._name, str(exc)) from exc
            except library.ClientError as exc:
                raise StageError(self._name, str(exc)) from exc

    async def close(self) -> None:
        """Close the connections."""
        await self._client.close()


class RemoteModel[ResultT]:
    """A model on another server, bound to the model that calls it: ``self.find``.

    Parameters
    ----------
    name : str
        Attribute it is assigned to.
    runtime : RemoteRuntime | None
        Runtime of the engine; ``None`` outside an engine.
    """

    def __init__(self, name: str, runtime: RemoteRuntime | None) -> None:
        self._name: str = name
        self._runtime: RemoteRuntime | None = runtime

    async def __call__(self, item: object, /, **params: object) -> ResultT:
        """Send one input; its server batches it with those of others.

        Parameters
        ----------
        item : object
            The input: an image as an array or an ``ImageFile``, a text, or a
            row.
        **params : object
            Parameters of the remote model.

        Returns
        -------
        ResultT
            The same result as from ``anybatch_client``.

        Raises
        ------
        RuntimeError
            If the model is not run by an engine.
        """
        if self._runtime is None:
            raise RuntimeError(f"{self._name!r} can be called only while the model is run by anybatch.Engine.")
        connection, request = self._runtime.remote(self._name), current_request.get()
        if request is None:
            return cast(ResultT, await connection.call(item, params))
        request.has_reached_model = True
        timing = request.remotes.setdefault(self._name, RemoteTiming())
        timing.begin(time.monotonic())
        try:
            return cast(ResultT, await connection.call(item, params))
        finally:
            timing.end(time.monotonic())

    async def map(self, items: Iterable[object], /, **params: object) -> list[ResultT]:
        """Send several inputs at the same time, each as a request of its own.

        A load balancer can then spread them over the replicas.

        Parameters
        ----------
        items : Iterable[object]
            The inputs; may be empty.
        **params : object
            Parameters of the remote model, shared by all inputs.

        Returns
        -------
        list[ResultT]
            Results in the order of `items`. If one fails, the others are
            cancelled.
        """
        tasks = [asyncio.create_task(self(item, **params)) for item in items]
        try:
            return list(await asyncio.gather(*tasks))
        finally:
            for task in tasks:
                _ = task.cancel()  # False only for a finished task.
            _ = await asyncio.gather(*tasks, return_exceptions=True)  # Nothing outlives the request.


class RemoteMethod[ResultT]:
    """Descriptor behind :func:`use`; on an instance it gives a :class:`RemoteModel`.

    Parameters
    ----------
    url : str
        Address of the server.
    task : str | None
        Its task; ``None`` to ask the server.
    api_key : str | None
        Its key.
    max_concurrency : int
        Most requests at a time.
    """

    def __init__(self, url: str, task: str | None, api_key: str | None, max_concurrency: int) -> None:
        self.url: str = url
        self.task: str | None = task
        self.api_key: str | None = api_key
        self.max_concurrency: int = max_concurrency
        self._name: str = "remote"

    def __set_name__(self, owner: type, name: str) -> None:
        """Remember the attribute name.

        Parameters
        ----------
        owner : type
            Class being defined.
        name : str
            Attribute it is assigned to.
        """
        self._name = name

    @overload
    def __get__(self, instance: None, owner: type) -> Self: ...

    @overload
    def __get__(self, instance: object, owner: type) -> RemoteModel[ResultT]: ...

    def __get__(self, instance: object | None, owner: type) -> Self | RemoteModel[ResultT]:
        """Bind to a model.

        Parameters
        ----------
        instance : object | None
            Model, or ``None`` when accessed on the class.
        owner : type
            Class of the model.

        Returns
        -------
        Self | RemoteModel[ResultT]
            The descriptor itself on the class, something to call on an
            instance.
        """
        if instance is None:
            return self
        return RemoteModel(self._name, cast(RemoteRuntime | None, getattr(instance, _RUNTIME_ATTRIBUTE, None)))


@overload
def use(
    url: str, task: Literal["detect"], *, api_key: str | None = None, max_concurrency: int = 64
) -> "RemoteMethod[DetectResult]": ...


@overload
def use(
    url: str, task: Literal["segment"], *, api_key: str | None = None, max_concurrency: int = 64
) -> "RemoteMethod[SegmentResult]": ...


@overload
def use(
    url: str, task: Literal["ocr"], *, api_key: str | None = None, max_concurrency: int = 64
) -> "RemoteMethod[OcrResult]": ...


@overload
def use(
    url: str, task: Literal["classify"], *, api_key: str | None = None, max_concurrency: int = 64
) -> "RemoteMethod[ClassifyResult]": ...


@overload
def use(
    url: str, task: Literal["embeddings"], *, api_key: str | None = None, max_concurrency: int = 64
) -> "RemoteMethod[EmbeddingsResult]": ...


@overload
def use(
    url: str, task: Literal["ner"], *, api_key: str | None = None, max_concurrency: int = 64
) -> "RemoteMethod[NerResult]": ...


@overload
def use(
    url: str, task: Literal["predict"], *, api_key: str | None = None, max_concurrency: int = 64
) -> "RemoteMethod[PredictResult]": ...


@overload
def use(
    url: str, task: str | None = None, *, api_key: str | None = None, max_concurrency: int = 64
) -> RemoteMethod[Any]: ...


def use(
    url: str, task: str | None = None, *, api_key: str | None = None, max_concurrency: int = 64
) -> RemoteMethod[Any]:
    """Call a model on another anybatch server like a stage of this one.

    Parameters
    ----------
    url : str
        Address of the server, or of a load balancer in front of its replicas.
    task : str | None
        Task of the model. It tells an editor what the result is; without it
        the server is asked before the first call.
    api_key : str | None
        Key of the server, if it requires one.
    max_concurrency : int
        Most requests at a time, over all requests to this model; the others
        wait here.

    Returns
    -------
    RemoteMethod[Any]
        Assign it to an attribute in the class.

    Raises
    ------
    ValueError
        If `max_concurrency` is less than 1.

    Examples
    --------
    ::

        class ReadTags(ab.Model):
            task = "tags"
            find = ab.use("http://yolo:8000", "detect")
            read = ab.use("http://ocr:8000", "ocr")

            async def run(self, photo: ab.ImageFile) -> list[str]:
                found = await self.find(photo, conf=0.4)
                crops = await self.offload(cut, photo.pixels, found.detections)
                return [result.text for result in await self.read.map(crops)]
    """
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be at least 1, got {max_concurrency}.")
    return RemoteMethod(url, task, api_key, max_concurrency)


def connect(model: object) -> dict[str, RemoteConnection]:
    """Prepare the connections of a model; nothing is sent yet.

    Parameters
    ----------
    model : object
        The model.

    Returns
    -------
    dict[str, RemoteConnection]
        By attribute; empty if the model calls no others.
    """
    found: dict[str, RemoteConnection] = {}
    for name in dir(type(model)):
        options = getattr(type(model), name, None)
        if isinstance(options, RemoteMethod):
            found[name] = RemoteConnection(name, options)
    return found


# Names in anybatch_client, which is imported only when it is needed.
_RESULT_TYPES: Mapping[str, str] = {
    "detect": "DetectResult",
    "segment": "SegmentResult",
    "ocr": "OcrResult",
    "classify": "ClassifyResult",
    "embeddings": "EmbeddingsResult",
    "ner": "NerResult",
    "rerank": "RerankResult",
    "predict": "PredictResult",
}


def _import_client() -> ModuleType:
    """Import the client.

    Returns
    -------
    ModuleType
        ``anybatch_client``.

    Raises
    ------
    ImportError
        If it is not installed.
    """
    try:
        return importlib.import_module("anybatch_client")
    except ImportError as exc:
        raise ImportError('ab.use() needs the client: pip install "anybatch[remote]"') from exc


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
