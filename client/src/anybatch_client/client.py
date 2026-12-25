"""The two clients: ``Client`` blocks, ``AsyncClient`` is awaited.

Each task has two methods. ``detect`` takes one input and returns one result;
``detect_many`` takes a list and returns a list. They are separate because a
list can be a single input: ``[5.1, 3.5]`` is one row of a table.
"""

import time
from collections.abc import Mapping, Sequence
from os import PathLike
from types import TracebackType
from typing import Self, Unpack, overload
from urllib.parse import quote

import anyio
import anyio.to_thread
import httpx2

from anybatch_client._protocol import (
    FileInput,
    Payload,
    as_files,
    build_payload,
    check_url,
    is_retried,
    response_error,
    retry_delay,
)
from anybatch_client.errors import APIConnectionError, APITimeoutError
from anybatch_client.params import ClassifyParams, DetectParams, EmbeddingsParams, OcrParams, SegmentParams
from anybatch_client.results import (
    ClassifyResult,
    DetectResult,
    EmbeddingsResult,
    ModelInfo,
    OcrResult,
    PredictResult,
    Result,
    SegmentResult,
    parse_models,
    parse_results,
)

# A little longer than the 60 seconds after which a server answers 504, so
# that its explanation arrives before the client gives up.
_DEFAULT_TIMEOUT_SECONDS = 65.0
_DEFAULT_MAX_RETRIES = 2
_MODELS_PATH = "/v1/models"


class _BaseClient:
    """Settings common to both clients.

    Parameters
    ----------
    base_url : str
        Address of the server.
    api_key : str | None
        Key to send with every request.
    timeout : float
        Seconds to wait for the server, for each attempt.
    max_retries : int
        Most repeats of a request.
    """

    def __init__(self, base_url: str, api_key: str | None, timeout: float, max_retries: int) -> None:
        if max_retries < 0:
            raise ValueError(f"max_retries must not be negative, got {max_retries}.")
        self._base_url: str = check_url(base_url)
        self._headers: dict[str, str] = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._timeout: float = timeout
        self._max_retries: int = max_retries

    def _delay_after_response(self, attempt: int, response: httpx2.Response) -> float | None:
        """Decide whether to repeat a request that was answered.

        Parameters
        ----------
        attempt : int
            Number of retries made so far.
        response : httpx2.Response
            The answer.

        Returns
        -------
        float | None
            Seconds to wait before the retry, or ``None`` to keep the answer.
        """
        if attempt >= self._max_retries or not is_retried(response.status_code):
            return None
        return retry_delay(attempt, response.headers.get("Retry-After"))

    def _delay_after_error(self, attempt: int, error: httpx2.TransportError) -> float:
        """Decide whether to repeat a request that was not answered.

        A broken connection is safe to repeat: inference changes nothing on
        the server. A timeout is not repeated, since the wait was the limit
        the caller chose.

        Parameters
        ----------
        attempt : int
            Number of retries made so far.
        error : httpx2.TransportError
            What went wrong.

        Returns
        -------
        float
            Seconds to wait before the retry.

        Raises
        ------
        APITimeoutError
            If the server did not answer in time.
        APIConnectionError
            If the connection failed and no retry is left.
        """
        if isinstance(error, httpx2.TimeoutException):
            raise APITimeoutError(f"{self._base_url} did not answer within {self._timeout:g} s.") from error
        is_broken = isinstance(error, (httpx2.NetworkError, httpx2.RemoteProtocolError))
        if attempt >= self._max_retries or not is_broken:
            raise APIConnectionError(f"Cannot reach {self._base_url}: {error}") from error
        return retry_delay(attempt, None)


class Client(_BaseClient):
    """A client that waits for each answer.

    Threads may share one client; the server batches their requests.

    Parameters
    ----------
    base_url : str
        Address of the server, such as ``http://localhost:8000``.
    api_key : str | None
        Key of the server, if it requires one.
    timeout : float
        Seconds to wait for the server, for each attempt.
    max_retries : int
        How often a request is repeated after status 429 or 503 or a broken
        connection; 0 turns retries off.

    Examples
    --------
    ::

        with Client("http://localhost:8000") as client:
            result = client.detect("photo.jpg", conf=0.4)
            print(result.detections[0].label)
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = _DEFAULT_MAX_RETRIES,
    ) -> None:
        super().__init__(base_url, api_key, timeout, max_retries)
        self._http: httpx2.Client = self._build_http()

    def __enter__(self) -> Self:
        """Use the client in a ``with`` block, which closes it.

        Returns
        -------
        Self
            The client.
        """
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Close the client.

        Parameters
        ----------
        kind : type[BaseException] | None
            Type of the error that ended the block.
        error : BaseException | None
            The error.
        traceback : TracebackType | None
            Its traceback.
        """
        self.close()

    def close(self) -> None:
        """Close the connections; the client cannot be used afterwards."""
        self._http.close()

    def detect(self, image: FileInput, /, **params: Unpack[DetectParams]) -> DetectResult:
        """Find objects in one image.

        Parameters
        ----------
        image : FileInput
            Path of a file, or its content.
        **params : Unpack[DetectParams]
            Parameters of the model; see ``DetectParams``.

        Returns
        -------
        DetectResult
            The result.
        """
        return self._run("detect", as_files([image]), params, DetectResult)[0]

    def detect_many(self, images: Sequence[FileInput], /, **params: Unpack[DetectParams]) -> list[DetectResult]:
        """Find objects in several images.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        images : Sequence[FileInput]
            Paths of files, or their contents.
        **params : Unpack[DetectParams]
            Parameters of the model; see ``DetectParams``.

        Returns
        -------
        list[DetectResult]
            One result for each input, in order.
        """
        return self._run("detect", as_files(images), params, DetectResult)

    def segment(self, image: FileInput, /, **params: Unpack[SegmentParams]) -> SegmentResult:
        """Find objects and their masks in one image.

        Parameters
        ----------
        image : FileInput
            Path of a file, or its content.
        **params : Unpack[SegmentParams]
            Parameters of the model; see ``SegmentParams``.

        Returns
        -------
        SegmentResult
            The result.
        """
        return self._run("segment", as_files([image]), params, SegmentResult)[0]

    def segment_many(self, images: Sequence[FileInput], /, **params: Unpack[SegmentParams]) -> list[SegmentResult]:
        """Find objects and their masks in several images.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        images : Sequence[FileInput]
            Paths of files, or their contents.
        **params : Unpack[SegmentParams]
            Parameters of the model; see ``SegmentParams``.

        Returns
        -------
        list[SegmentResult]
            One result for each input, in order.
        """
        return self._run("segment", as_files(images), params, SegmentResult)

    def ocr(self, image: FileInput, /, **params: Unpack[OcrParams]) -> OcrResult:
        """Read the text of one image.

        Parameters
        ----------
        image : FileInput
            Path of a file, or its content.
        **params : Unpack[OcrParams]
            Parameters of the model; see ``OcrParams``.

        Returns
        -------
        OcrResult
            The result.
        """
        return self._run("ocr", as_files([image]), params, OcrResult)[0]

    def ocr_many(self, images: Sequence[FileInput], /, **params: Unpack[OcrParams]) -> list[OcrResult]:
        """Read the text of several images.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        images : Sequence[FileInput]
            Paths of files, or their contents.
        **params : Unpack[OcrParams]
            Parameters of the model; see ``OcrParams``.

        Returns
        -------
        list[OcrResult]
            One result for each input, in order.
        """
        return self._run("ocr", as_files(images), params, OcrResult)

    def classify(self, item: object, /, **params: Unpack[ClassifyParams]) -> ClassifyResult:
        """Classify one input.

        Parameters
        ----------
        item : object
            A row as a list or a dict, a text as ``str``, or a file as ``Path``
            or ``bytes``.
        **params : Unpack[ClassifyParams]
            Parameters of the model; see ``ClassifyParams``.

        Returns
        -------
        ClassifyResult
            The result.
        """
        return self._run("classify", [item], params, ClassifyResult)[0]

    def classify_many(self, items: Sequence[object], /, **params: Unpack[ClassifyParams]) -> list[ClassifyResult]:
        """Classify several inputs.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        items : Sequence[object]
            Inputs in the forms ``classify`` accepts.
        **params : Unpack[ClassifyParams]
            Parameters of the model; see ``ClassifyParams``.

        Returns
        -------
        list[ClassifyResult]
            One result for each input, in order.
        """
        return self._run("classify", items, params, ClassifyResult)

    def embeddings(self, text: str, /, **params: Unpack[EmbeddingsParams]) -> EmbeddingsResult:
        """Turn one text into a vector.

        Parameters
        ----------
        text : str
            The text.
        **params : Unpack[EmbeddingsParams]
            Parameters of the model; see ``EmbeddingsParams``.

        Returns
        -------
        EmbeddingsResult
            The result.
        """
        return self._run("embeddings", [text], params, EmbeddingsResult)[0]

    def embeddings_many(self, texts: Sequence[str], /, **params: Unpack[EmbeddingsParams]) -> list[EmbeddingsResult]:
        """Turn several texts into vectors.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        texts : Sequence[str]
            The texts.
        **params : Unpack[EmbeddingsParams]
            Parameters of the model; see ``EmbeddingsParams``.

        Returns
        -------
        list[EmbeddingsResult]
            One result for each text, in order.
        """
        return self._run("embeddings", texts, params, EmbeddingsResult)

    def predict(self, item: object, /) -> PredictResult:
        """Predict a value for one input.

        Parameters
        ----------
        item : object
            A row as a list or a dict, a text as ``str``, or a file as ``Path``
            or ``bytes``.

        Returns
        -------
        PredictResult
            The result.
        """
        return self._run("predict", [item], {}, PredictResult)[0]

    def predict_many(self, items: Sequence[object], /) -> list[PredictResult]:
        """Predict values for several inputs.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        items : Sequence[object]
            Inputs in the forms ``predict`` accepts.

        Returns
        -------
        list[PredictResult]
            One result for each input, in order.
        """
        return self._run("predict", items, {}, PredictResult)

    @overload
    def infer(self, task: str, item: object, /, *, result_type: None = None, **params: object) -> Result: ...

    @overload
    def infer[ResultT: Result](
        self, task: str, item: object, /, *, result_type: type[ResultT], **params: object
    ) -> ResultT: ...

    def infer(self, task: str, item: object, /, *, result_type: type[Result] | None = None, **params: object) -> Result:
        """Run a model with a task of its own on one input.

        Parameters
        ----------
        task : str
            Task of the model: the last part of its address, ``/v1/<task>``.
        item : object
            A row as a list or a dict, a text as ``str``, or a file as ``Path``
            or ``bytes``.
        result_type : type[Result] | None
            Class of the result, with the fields the model returns. Without
            it, any fields are accepted. A value that is not an object is in ``output``.
        **params : object
            Parameters of the model.

        Returns
        -------
        Result
            The result.
        """
        return self._run(task, [item], params, result_type or Result)[0]

    @overload
    def infer_many(
        self, task: str, items: Sequence[object], /, *, result_type: None = None, **params: object
    ) -> list[Result]: ...

    @overload
    def infer_many[ResultT: Result](
        self, task: str, items: Sequence[object], /, *, result_type: type[ResultT], **params: object
    ) -> list[ResultT]: ...

    def infer_many(
        self, task: str, items: Sequence[object], /, *, result_type: type[Result] | None = None, **params: object
    ) -> Sequence[Result]:
        """Run a model with a task of its own on several inputs.

        Parameters
        ----------
        task : str
            Task of the model: the last part of its address, ``/v1/<task>``.
        items : Sequence[object]
            Inputs in the forms ``infer`` accepts.
        result_type : type[Result] | None
            Class of the result, with the fields the model returns. Without
            it, any fields are accepted. A value that is not an object is in ``output``.
        **params : object
            Parameters of the model.

        Returns
        -------
        Sequence[Result]
            One result for each input, in order.
        """
        return self._run(task, items, params, result_type or Result)

    def models(self) -> list[ModelInfo]:
        """List the models of the server; an anybatch server runs one.

        Returns
        -------
        list[ModelInfo]
            Name and task of each model.
        """
        return parse_models(self._request("GET", _MODELS_PATH, None))

    def _run[ResultT: Result](
        self, task: str, inputs: Sequence[object], params: Mapping[str, object], result_type: type[ResultT]
    ) -> list[ResultT]:
        """Send inputs and read their results.

        Parameters
        ----------
        task : str
            Task of the model.
        inputs : Sequence[object]
            Inputs, with files as path objects or ``bytes``.
        params : Mapping[str, object]
            Parameters of the model.
        result_type : type[ResultT]
            Class of each result.

        Returns
        -------
        list[ResultT]
            One result for each input, in order.
        """
        payload = build_payload(inputs, params)
        content = self._request("POST", f"/v1/{quote(task, safe='')}", payload)
        return parse_results(content, task, len(inputs), result_type)

    def _request(self, method: str, path: str, payload: Payload | None) -> bytes:
        """Send a request, repeating it after a passing error.

        Parameters
        ----------
        method : str
            HTTP method.
        path : str
            Path below the address of the server.
        payload : Payload | None
            Body, if there is one.

        Returns
        -------
        bytes
            Body of the successful answer.

        Raises
        ------
        APIStatusError
            If the server answered with an error.
        """
        attempt = 0
        while True:
            try:
                response = self._http.request(
                    method,
                    self._base_url + path,
                    content=payload.content if payload else None,
                    data=payload.fields if payload else None,
                    files=(payload.files or None) if payload else None,
                    headers=payload.headers if payload else None,
                )
            except httpx2.TransportError as exc:
                delay = self._delay_after_error(attempt, exc)
            else:
                if response.status_code == 200:
                    return response.content
                status_delay = self._delay_after_response(attempt, response)
                if status_delay is None:
                    raise response_error(response.status_code, response.content, path)
                delay = status_delay
            attempt += 1
            self._sleep(delay)

    def _sleep(self, seconds: float) -> None:
        """Wait before a retry; tests replace it.

        Parameters
        ----------
        seconds : float
            How long.
        """
        time.sleep(seconds)

    def _build_http(self) -> httpx2.Client:
        """Create the HTTP client; tests replace it.

        Returns
        -------
        httpx2.Client
            Client that keeps connections open between requests.
        """
        # Client allows 100 connections by default and lets other requests wait
        # for one, which would keep the server from batching them. The server
        # has a limit of its own.
        return httpx2.Client(
            headers=self._headers,
            timeout=self._timeout,
            limits=httpx2.Limits(max_connections=None, max_keepalive_connections=100),
        )


class AsyncClient(_BaseClient):
    """A client for asyncio and trio.

    Send requests concurrently to let the server batch them. Use a client in
    one event loop only.

    Parameters
    ----------
    base_url : str
        Address of the server, such as ``http://localhost:8000``.
    api_key : str | None
        Key of the server, if it requires one.
    timeout : float
        Seconds to wait for the server, for each attempt.
    max_retries : int
        How often a request is repeated after status 429 or 503 or a broken
        connection; 0 turns retries off.

    Examples
    --------
    ::

        async with AsyncClient("http://localhost:8000") as client:
            results = await asyncio.gather(*(client.detect(path) for path in paths))
    """

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = _DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = _DEFAULT_MAX_RETRIES,
    ) -> None:
        super().__init__(base_url, api_key, timeout, max_retries)
        self._http: httpx2.AsyncClient = self._build_http()

    async def __aenter__(self) -> Self:
        """Use the client in a ``async with`` block, which closes it.

        Returns
        -------
        Self
            The client.
        """
        return self

    async def __aexit__(
        self, kind: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """Close the client.

        Parameters
        ----------
        kind : type[BaseException] | None
            Type of the error that ended the block.
        error : BaseException | None
            The error.
        traceback : TracebackType | None
            Its traceback.
        """
        await self.close()

    async def close(self) -> None:
        """Close the connections; the client cannot be used afterwards."""
        await self._http.aclose()

    async def detect(self, image: FileInput, /, **params: Unpack[DetectParams]) -> DetectResult:
        """Find objects in one image.

        Parameters
        ----------
        image : FileInput
            Path of a file, or its content.
        **params : Unpack[DetectParams]
            Parameters of the model; see ``DetectParams``.

        Returns
        -------
        DetectResult
            The result.
        """
        return (await self._run("detect", as_files([image]), params, DetectResult))[0]

    async def detect_many(self, images: Sequence[FileInput], /, **params: Unpack[DetectParams]) -> list[DetectResult]:
        """Find objects in several images.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        images : Sequence[FileInput]
            Paths of files, or their contents.
        **params : Unpack[DetectParams]
            Parameters of the model; see ``DetectParams``.

        Returns
        -------
        list[DetectResult]
            One result for each input, in order.
        """
        return await self._run("detect", as_files(images), params, DetectResult)

    async def segment(self, image: FileInput, /, **params: Unpack[SegmentParams]) -> SegmentResult:
        """Find objects and their masks in one image.

        Parameters
        ----------
        image : FileInput
            Path of a file, or its content.
        **params : Unpack[SegmentParams]
            Parameters of the model; see ``SegmentParams``.

        Returns
        -------
        SegmentResult
            The result.
        """
        return (await self._run("segment", as_files([image]), params, SegmentResult))[0]

    async def segment_many(
        self, images: Sequence[FileInput], /, **params: Unpack[SegmentParams]
    ) -> list[SegmentResult]:
        """Find objects and their masks in several images.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        images : Sequence[FileInput]
            Paths of files, or their contents.
        **params : Unpack[SegmentParams]
            Parameters of the model; see ``SegmentParams``.

        Returns
        -------
        list[SegmentResult]
            One result for each input, in order.
        """
        return await self._run("segment", as_files(images), params, SegmentResult)

    async def ocr(self, image: FileInput, /, **params: Unpack[OcrParams]) -> OcrResult:
        """Read the text of one image.

        Parameters
        ----------
        image : FileInput
            Path of a file, or its content.
        **params : Unpack[OcrParams]
            Parameters of the model; see ``OcrParams``.

        Returns
        -------
        OcrResult
            The result.
        """
        return (await self._run("ocr", as_files([image]), params, OcrResult))[0]

    async def ocr_many(self, images: Sequence[FileInput], /, **params: Unpack[OcrParams]) -> list[OcrResult]:
        """Read the text of several images.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        images : Sequence[FileInput]
            Paths of files, or their contents.
        **params : Unpack[OcrParams]
            Parameters of the model; see ``OcrParams``.

        Returns
        -------
        list[OcrResult]
            One result for each input, in order.
        """
        return await self._run("ocr", as_files(images), params, OcrResult)

    async def classify(self, item: object, /, **params: Unpack[ClassifyParams]) -> ClassifyResult:
        """Classify one input.

        Parameters
        ----------
        item : object
            A row as a list or a dict, a text as ``str``, or a file as ``Path``
            or ``bytes``.
        **params : Unpack[ClassifyParams]
            Parameters of the model; see ``ClassifyParams``.

        Returns
        -------
        ClassifyResult
            The result.
        """
        return (await self._run("classify", [item], params, ClassifyResult))[0]

    async def classify_many(self, items: Sequence[object], /, **params: Unpack[ClassifyParams]) -> list[ClassifyResult]:
        """Classify several inputs.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        items : Sequence[object]
            Inputs in the forms ``classify`` accepts.
        **params : Unpack[ClassifyParams]
            Parameters of the model; see ``ClassifyParams``.

        Returns
        -------
        list[ClassifyResult]
            One result for each input, in order.
        """
        return await self._run("classify", items, params, ClassifyResult)

    async def embeddings(self, text: str, /, **params: Unpack[EmbeddingsParams]) -> EmbeddingsResult:
        """Turn one text into a vector.

        Parameters
        ----------
        text : str
            The text.
        **params : Unpack[EmbeddingsParams]
            Parameters of the model; see ``EmbeddingsParams``.

        Returns
        -------
        EmbeddingsResult
            The result.
        """
        return (await self._run("embeddings", [text], params, EmbeddingsResult))[0]

    async def embeddings_many(
        self, texts: Sequence[str], /, **params: Unpack[EmbeddingsParams]
    ) -> list[EmbeddingsResult]:
        """Turn several texts into vectors.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        texts : Sequence[str]
            The texts.
        **params : Unpack[EmbeddingsParams]
            Parameters of the model; see ``EmbeddingsParams``.

        Returns
        -------
        list[EmbeddingsResult]
            One result for each text, in order.
        """
        return await self._run("embeddings", texts, params, EmbeddingsResult)

    async def predict(self, item: object, /) -> PredictResult:
        """Predict a value for one input.

        Parameters
        ----------
        item : object
            A row as a list or a dict, a text as ``str``, or a file as ``Path``
            or ``bytes``.

        Returns
        -------
        PredictResult
            The result.
        """
        return (await self._run("predict", [item], {}, PredictResult))[0]

    async def predict_many(self, items: Sequence[object], /) -> list[PredictResult]:
        """Predict values for several inputs.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        items : Sequence[object]
            Inputs in the forms ``predict`` accepts.

        Returns
        -------
        list[PredictResult]
            One result for each input, in order.
        """
        return await self._run("predict", items, {}, PredictResult)

    @overload
    async def infer(self, task: str, item: object, /, *, result_type: None = None, **params: object) -> Result: ...

    @overload
    async def infer[ResultT: Result](
        self, task: str, item: object, /, *, result_type: type[ResultT], **params: object
    ) -> ResultT: ...

    async def infer(
        self, task: str, item: object, /, *, result_type: type[Result] | None = None, **params: object
    ) -> Result:
        """Run a model with a task of its own on one input.

        Parameters
        ----------
        task : str
            Task of the model: the last part of its address, ``/v1/<task>``.
        item : object
            A row as a list or a dict, a text as ``str``, or a file as ``Path``
            or ``bytes``.
        result_type : type[Result] | None
            Class of the result, with the fields the model returns. Without
            it, any fields are accepted. A value that is not an object is in ``output``.
        **params : object
            Parameters of the model.

        Returns
        -------
        Result
            The result.
        """
        return (await self._run(task, [item], params, result_type or Result))[0]

    @overload
    async def infer_many(
        self, task: str, items: Sequence[object], /, *, result_type: None = None, **params: object
    ) -> list[Result]: ...

    @overload
    async def infer_many[ResultT: Result](
        self, task: str, items: Sequence[object], /, *, result_type: type[ResultT], **params: object
    ) -> list[ResultT]: ...

    async def infer_many(
        self, task: str, items: Sequence[object], /, *, result_type: type[Result] | None = None, **params: object
    ) -> Sequence[Result]:
        """Run a model with a task of its own on several inputs.

        Parameters
        ----------
        task : str
            Task of the model: the last part of its address, ``/v1/<task>``.
        items : Sequence[object]
            Inputs in the forms ``infer`` accepts.
        result_type : type[Result] | None
            Class of the result, with the fields the model returns. Without
            it, any fields are accepted. A value that is not an object is in ``output``.
        **params : object
            Parameters of the model.

        Returns
        -------
        Sequence[Result]
            One result for each input, in order.
        """
        return await self._run(task, items, params, result_type or Result)

    async def models(self) -> list[ModelInfo]:
        """List the models of the server; an anybatch server runs one.

        Returns
        -------
        list[ModelInfo]
            Name and task of each model.
        """
        return parse_models(await self._request("GET", _MODELS_PATH, None))

    async def _run[ResultT: Result](
        self, task: str, inputs: Sequence[object], params: Mapping[str, object], result_type: type[ResultT]
    ) -> list[ResultT]:
        """Send inputs and read their results.

        Parameters
        ----------
        task : str
            Task of the model.
        inputs : Sequence[object]
            Inputs, with files as path objects or ``bytes``.
        params : Mapping[str, object]
            Parameters of the model.
        result_type : type[ResultT]
            Class of each result.

        Returns
        -------
        list[ResultT]
            One result for each input, in order.
        """
        if any(isinstance(item, PathLike) for item in inputs):
            # Reading files from a disk would stall the event loop.
            payload = await anyio.to_thread.run_sync(build_payload, inputs, params)
        else:
            # The switch to a thread costs more than encoding a row.
            payload = build_payload(inputs, params)
        content = await self._request("POST", f"/v1/{quote(task, safe='')}", payload)
        return parse_results(content, task, len(inputs), result_type)

    async def _request(self, method: str, path: str, payload: Payload | None) -> bytes:
        """Send a request, repeating it after a passing error.

        Parameters
        ----------
        method : str
            HTTP method.
        path : str
            Path below the address of the server.
        payload : Payload | None
            Body, if there is one.

        Returns
        -------
        bytes
            Body of the successful answer.

        Raises
        ------
        APIStatusError
            If the server answered with an error.
        """
        attempt = 0
        while True:
            try:
                response = await self._http.request(
                    method,
                    self._base_url + path,
                    content=payload.content if payload else None,
                    data=payload.fields if payload else None,
                    files=(payload.files or None) if payload else None,
                    headers=payload.headers if payload else None,
                )
            except httpx2.TransportError as exc:
                delay = self._delay_after_error(attempt, exc)
            else:
                if response.status_code == 200:
                    return response.content
                status_delay = self._delay_after_response(attempt, response)
                if status_delay is None:
                    raise response_error(response.status_code, response.content, path)
                delay = status_delay
            attempt += 1
            await self._sleep(delay)

    async def _sleep(self, seconds: float) -> None:
        """Wait before a retry; tests replace it.

        Parameters
        ----------
        seconds : float
            How long.
        """
        await anyio.sleep(seconds)

    def _build_http(self) -> httpx2.AsyncClient:
        """Create the HTTP client; tests replace it.

        Returns
        -------
        httpx2.AsyncClient
            Client that keeps connections open between requests.
        """
        # AsyncClient allows 100 connections by default and lets other requests wait
        # for one, which would keep the server from batching them. The server
        # has a limit of its own.
        return httpx2.AsyncClient(
            headers=self._headers,
            timeout=self._timeout,
            limits=httpx2.Limits(max_connections=None, max_keepalive_connections=100),
        )
