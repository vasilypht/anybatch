"""The two clients: ``Client`` blocks, ``AsyncClient`` is awaited.

Each task has two methods. ``detect`` takes one input and returns one result;
``detect_many`` takes a list and returns a list. They are separate because a
list can be a single input: ``[5.1, 3.5]`` is one row of a table.
"""

import time
from collections.abc import Mapping, Sequence
from os import PathLike
from types import TracebackType
from typing import Literal, Self, Unpack, cast, overload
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
from anybatch_client.errors import APIConnectionError, APITimeoutError, BadRequestError
from anybatch_client.jobs import AsyncJob, Job, job_path
from anybatch_client.params import (
    ClassifyParams,
    DetectParams,
    EmbeddingsParams,
    NerParams,
    OcrParams,
    RerankParams,
    SegmentParams,
    TranscribeParams,
)
from anybatch_client.results import (
    ClassifyResult,
    DetectResult,
    EmbeddingsResult,
    ModelInfo,
    NerResult,
    OcrResult,
    PredictResult,
    RerankResult,
    Result,
    SegmentResult,
    TranscribeResult,
    parse_models,
    parse_results,
)

# A little longer than the 60 seconds after which a server answers 504, so
# that its explanation arrives before the client gives up.
_DEFAULT_TIMEOUT_SECONDS = 65.0
_DEFAULT_MAX_RETRIES = 2
_MODELS_PATH = "/v1/models"
# What the server calls the form of a vector, and the compact form of it.
_VECTOR_FORMAT = "encoding_format"
_COMPACT_VECTORS: Mapping[str, object] = {_VECTOR_FORMAT: "base64"}
_FILE_TASKS = frozenset({"detect", "segment", "ocr", "transcribe"})
_RESULT_TYPES: Mapping[str, type[Result]] = {
    "detect": DetectResult,
    "segment": SegmentResult,
    "ocr": OcrResult,
    "transcribe": TranscribeResult,
    "classify": ClassifyResult,
    "embeddings": EmbeddingsResult,
    "ner": NerResult,
    "rerank": RerankResult,
    "predict": PredictResult,
}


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
        # Turned off by the first model that does not know the parameter.
        self._asks_compact_vectors: bool = True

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

    def _delay_after_error(self, attempt: int, error: httpx2.TransportError, *, is_repeatable: bool) -> float:
        """Decide whether to repeat a request that was not answered.

        A broken connection is safe to repeat: inference changes nothing on
        the server. Only a background job might be created twice, so it is
        sent again only if there was no connection at all. A timeout is not repeated, since the wait was the limit
        the caller chose.

        Parameters
        ----------
        attempt : int
            Number of retries made so far.
        error : httpx2.TransportError
            What went wrong.
        is_repeatable : bool
            Whether the server may get the request twice.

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
        broken = (httpx2.NetworkError, httpx2.RemoteProtocolError) if is_repeatable else httpx2.ConnectError
        is_broken = isinstance(error, broken)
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

    def transcribe(self, recording: FileInput, /, **params: Unpack[TranscribeParams]) -> TranscribeResult:
        """Turn one recording into text.

        Parameters
        ----------
        recording : FileInput
            Path of a file, or its content.
        **params : Unpack[TranscribeParams]
            Parameters of the model; see ``TranscribeParams``.

        Returns
        -------
        TranscribeResult
            The result.
        """
        return self._run("transcribe", as_files([recording]), params, TranscribeResult)[0]

    def transcribe_many(
        self, recordings: Sequence[FileInput], /, **params: Unpack[TranscribeParams]
    ) -> list[TranscribeResult]:
        """Turn several recordings into text.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        recordings : Sequence[FileInput]
            Paths of files, or their contents.
        **params : Unpack[TranscribeParams]
            Parameters of the model; see ``TranscribeParams``.

        Returns
        -------
        list[TranscribeResult]
            One result for each input, in order.
        """
        return self._run("transcribe", as_files(recordings), params, TranscribeResult)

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
        return self._embed([text], params)[0]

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
        return self._embed(texts, params)

    def ner(self, text: str, /, **params: Unpack[NerParams]) -> NerResult:
        """Find the entities of one text.

        Parameters
        ----------
        text : str
            The text.
        **params : Unpack[NerParams]
            Parameters of the model; see ``NerParams``.

        Returns
        -------
        NerResult
            The result.
        """
        return self._run("ner", [text], params, NerResult)[0]

    def ner_many(self, texts: Sequence[str], /, **params: Unpack[NerParams]) -> list[NerResult]:
        """Find the entities of several texts.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        texts : Sequence[str]
            The texts.
        **params : Unpack[NerParams]
            Parameters of the model; see ``NerParams``.

        Returns
        -------
        list[NerResult]
            One result for each text, in order.
        """
        return self._run("ner", texts, params, NerResult)

    def rerank(self, query: str, documents: Sequence[str], /, **params: Unpack[RerankParams]) -> RerankResult:
        """Order documents by relevance to a query.

        Parameters
        ----------
        query : str
            What is searched for.
        documents : Sequence[str]
            Texts to score; at least one.
        **params : Unpack[RerankParams]
            Parameters of the model; see ``RerankParams``.

        Returns
        -------
        RerankResult
            The result, with the best document first.
        """
        return self._run("rerank", [{"query": query, "documents": documents}], params, RerankResult)[0]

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

    @overload
    def infer_regions(
        self,
        task: str,
        image: FileInput,
        /,
        regions: Sequence[Sequence[float]],
        *,
        result_type: None = None,
        **params: object,
    ) -> list[Result]: ...

    @overload
    def infer_regions[ResultT: Result](
        self,
        task: str,
        image: FileInput,
        /,
        regions: Sequence[Sequence[float]],
        *,
        result_type: type[ResultT],
        **params: object,
    ) -> list[ResultT]: ...

    def infer_regions(
        self,
        task: str,
        image: FileInput,
        /,
        regions: Sequence[Sequence[float]],
        *,
        result_type: type[Result] | None = None,
        **params: object,
    ) -> Sequence[Result]:
        """Run a model on parts of one image, as if each were an image of its own.

        The image is sent and decoded once, which is faster than cutting the
        parts out here.

        Parameters
        ----------
        task : str
            Task of the model, such as ``ocr``.
        image : FileInput
            Path or content of the image.
        regions : Sequence[Sequence[float]]
            ``x1, y1, x2, y2`` of each part, in pixels of the image.
        result_type : type[Result] | None
            Class of the result, such as ``OcrResult``. Without it, any fields
            are accepted.
        **params : object
            Parameters of the model.

        Returns
        -------
        Sequence[Result]
            One result for each part, in order. Coordinates in it count from
            the corner of the part.
        """
        boxes = [[float(number) for number in box] for box in regions]
        if not boxes:
            return []
        return self._run(task, as_files([image]), {**params, "regions": boxes}, result_type or Result, len(boxes))

    @overload
    def submit(
        self, task: Literal["detect"], items: Sequence[FileInput], /, *, result_type: None = None, **params: object
    ) -> Job[DetectResult]: ...

    @overload
    def submit(
        self, task: Literal["segment"], items: Sequence[FileInput], /, *, result_type: None = None, **params: object
    ) -> Job[SegmentResult]: ...

    @overload
    def submit(
        self, task: Literal["ocr"], items: Sequence[FileInput], /, *, result_type: None = None, **params: object
    ) -> Job[OcrResult]: ...

    @overload
    def submit(
        self, task: Literal["transcribe"], items: Sequence[FileInput], /, *, result_type: None = None, **params: object
    ) -> Job[TranscribeResult]: ...

    @overload
    def submit(
        self, task: Literal["classify"], items: Sequence[object], /, *, result_type: None = None, **params: object
    ) -> Job[ClassifyResult]: ...

    @overload
    def submit(
        self, task: Literal["embeddings"], items: Sequence[str], /, *, result_type: None = None, **params: object
    ) -> Job[EmbeddingsResult]: ...

    @overload
    def submit(
        self, task: Literal["ner"], items: Sequence[str], /, *, result_type: None = None, **params: object
    ) -> Job[NerResult]: ...

    @overload
    def submit(
        self,
        task: Literal["rerank"],
        items: Sequence[Mapping[str, object]],
        /,
        *,
        result_type: None = None,
        **params: object,
    ) -> Job[RerankResult]: ...

    @overload
    def submit(
        self, task: Literal["predict"], items: Sequence[object], /, *, result_type: None = None, **params: object
    ) -> Job[PredictResult]: ...

    @overload
    def submit(
        self, task: str, items: Sequence[object], /, *, result_type: None = None, **params: object
    ) -> Job[Result]: ...

    @overload
    def submit[ResultT: Result](
        self, task: str, items: Sequence[object], /, *, result_type: type[ResultT], **params: object
    ) -> Job[ResultT]: ...

    def submit(
        self, task: str, items: Sequence[object], /, *, result_type: type[Result] | None = None, **params: object
    ) -> Job[Result]:
        """Send inputs as a background job, without waiting for the results.

        The server has to run with ``--jobs-dir``. It computes the job while
        it has nothing more urgent to do, and keeps it over a restart.

        Parameters
        ----------
        task : str
            Task of the model, such as ``"ocr"``.
        items : Sequence[object]
            Inputs in the forms the method of the task accepts; for a task of
            your own, those of ``infer``.
        result_type : type[Result] | None
            Class of each result. By default the one of the task's method.
        **params : object
            Parameters of the model.

        Returns
        -------
        Job[Result]
            The job; its ``wait`` returns the results.
        """
        inputs, kind = _job_inputs(task, items), result_type or _RESULT_TYPES.get(task, Result)
        payload = build_payload(inputs, params, is_background=True)
        content = self._request("POST", f"/v1/{quote(task, safe='')}", payload, is_repeatable=False)
        return Job(content, kind, self._request, self._sleep)

    @overload
    def job(self, job_id: str, /, *, result_type: None = None) -> Job[Result]: ...

    @overload
    def job[ResultT: Result](self, job_id: str, /, *, result_type: type[ResultT]) -> Job[ResultT]: ...

    def job(self, job_id: str, /, *, result_type: type[Result] | None = None) -> Job[Result]:
        """Find a background job again, for example after a restart of the program.

        Parameters
        ----------
        job_id : str
            Its ``id``.
        result_type : type[Result] | None
            Class of each result, such as ``OcrResult``. Without it, any
            fields are accepted.

        Returns
        -------
        Job[Result]
            The job in its current state.
        """
        content = self._request("GET", job_path(job_id))
        return Job(content, result_type or Result, self._request, self._sleep)

    def models(self) -> list[ModelInfo]:
        """List the models of the server; an anybatch server runs one.

        Returns
        -------
        list[ModelInfo]
            Name and task of each model.
        """
        return parse_models(self._request("GET", _MODELS_PATH))

    def _embed(self, texts: Sequence[str], params: Mapping[str, object]) -> list[EmbeddingsResult]:
        """Get vectors as base64, or as numbers from a model that has only those.

        Base64 is several times shorter than numbers in JSON and holds the
        same 32-bit floats.

        Parameters
        ----------
        texts : Sequence[str]
            The texts.
        params : Mapping[str, object]
            Parameters of the model.

        Returns
        -------
        list[EmbeddingsResult]
            One result for each text, in order.

        Raises
        ------
        BadRequestError
            If the server refused the request for another reason.
        """
        if not self._asks_compact_vectors or _VECTOR_FORMAT in params:
            return self._run("embeddings", texts, params, EmbeddingsResult)
        try:
            return self._run("embeddings", texts, {**params, **_COMPACT_VECTORS}, EmbeddingsResult)
        except BadRequestError as exc:
            # A model of the user's own need not have the parameter.
            if _VECTOR_FORMAT not in exc.message:
                raise
        results = self._run("embeddings", texts, params, EmbeddingsResult)
        self._asks_compact_vectors = False
        return results

    def _run[ResultT: Result](
        self,
        task: str,
        inputs: Sequence[object],
        params: Mapping[str, object],
        result_type: type[ResultT],
        expected: int | None = None,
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
        expected : int | None
            Number of results, if it is not that of the inputs.

        Returns
        -------
        list[ResultT]
            The results, in order.
        """
        payload = build_payload(inputs, params)
        content = self._request("POST", f"/v1/{quote(task, safe='')}", payload)
        return parse_results(content, task, expected or len(inputs), result_type)

    def _request(self, method: str, path: str, payload: Payload | None = None, *, is_repeatable: bool = True) -> bytes:
        """Send a request, repeating it after a passing error.

        Parameters
        ----------
        method : str
            HTTP method.
        path : str
            Path below the address of the server.
        payload : Payload | None
            Body, if there is one.
        is_repeatable : bool
            Whether the server may get the request twice.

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
                delay = self._delay_after_error(attempt, exc, is_repeatable=is_repeatable)
            else:
                if response.status_code in (200, 202):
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

    async def transcribe(self, recording: FileInput, /, **params: Unpack[TranscribeParams]) -> TranscribeResult:
        """Turn one recording into text.

        Parameters
        ----------
        recording : FileInput
            Path of a file, or its content.
        **params : Unpack[TranscribeParams]
            Parameters of the model; see ``TranscribeParams``.

        Returns
        -------
        TranscribeResult
            The result.
        """
        return (await self._run("transcribe", as_files([recording]), params, TranscribeResult))[0]

    async def transcribe_many(
        self, recordings: Sequence[FileInput], /, **params: Unpack[TranscribeParams]
    ) -> list[TranscribeResult]:
        """Turn several recordings into text.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        recordings : Sequence[FileInput]
            Paths of files, or their contents.
        **params : Unpack[TranscribeParams]
            Parameters of the model; see ``TranscribeParams``.

        Returns
        -------
        list[TranscribeResult]
            One result for each input, in order.
        """
        return await self._run("transcribe", as_files(recordings), params, TranscribeResult)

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
        return (await self._embed([text], params))[0]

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
        return await self._embed(texts, params)

    async def ner(self, text: str, /, **params: Unpack[NerParams]) -> NerResult:
        """Find the entities of one text.

        Parameters
        ----------
        text : str
            The text.
        **params : Unpack[NerParams]
            Parameters of the model; see ``NerParams``.

        Returns
        -------
        NerResult
            The result.
        """
        return (await self._run("ner", [text], params, NerResult))[0]

    async def ner_many(self, texts: Sequence[str], /, **params: Unpack[NerParams]) -> list[NerResult]:
        """Find the entities of several texts.

        They travel in one request, so an error in one fails them all.

        Parameters
        ----------
        texts : Sequence[str]
            The texts.
        **params : Unpack[NerParams]
            Parameters of the model; see ``NerParams``.

        Returns
        -------
        list[NerResult]
            One result for each text, in order.
        """
        return await self._run("ner", texts, params, NerResult)

    async def rerank(self, query: str, documents: Sequence[str], /, **params: Unpack[RerankParams]) -> RerankResult:
        """Order documents by relevance to a query.

        Parameters
        ----------
        query : str
            What is searched for.
        documents : Sequence[str]
            Texts to score; at least one.
        **params : Unpack[RerankParams]
            Parameters of the model; see ``RerankParams``.

        Returns
        -------
        RerankResult
            The result, with the best document first.
        """
        return (await self._run("rerank", [{"query": query, "documents": documents}], params, RerankResult))[0]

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

    @overload
    async def infer_regions(
        self,
        task: str,
        image: FileInput,
        /,
        regions: Sequence[Sequence[float]],
        *,
        result_type: None = None,
        **params: object,
    ) -> list[Result]: ...

    @overload
    async def infer_regions[ResultT: Result](
        self,
        task: str,
        image: FileInput,
        /,
        regions: Sequence[Sequence[float]],
        *,
        result_type: type[ResultT],
        **params: object,
    ) -> list[ResultT]: ...

    async def infer_regions(
        self,
        task: str,
        image: FileInput,
        /,
        regions: Sequence[Sequence[float]],
        *,
        result_type: type[Result] | None = None,
        **params: object,
    ) -> Sequence[Result]:
        """Run a model on parts of one image, as if each were an image of its own.

        The image is sent and decoded once, which is faster than cutting the
        parts out here.

        Parameters
        ----------
        task : str
            Task of the model, such as ``ocr``.
        image : FileInput
            Path or content of the image.
        regions : Sequence[Sequence[float]]
            ``x1, y1, x2, y2`` of each part, in pixels of the image.
        result_type : type[Result] | None
            Class of the result, such as ``OcrResult``. Without it, any fields
            are accepted.
        **params : object
            Parameters of the model.

        Returns
        -------
        Sequence[Result]
            One result for each part, in order. Coordinates in it count from
            the corner of the part.
        """
        boxes = [[float(number) for number in box] for box in regions]
        if not boxes:
            return []
        return await self._run(task, as_files([image]), {**params, "regions": boxes}, result_type or Result, len(boxes))

    @overload
    async def submit(
        self, task: Literal["detect"], items: Sequence[FileInput], /, *, result_type: None = None, **params: object
    ) -> AsyncJob[DetectResult]: ...

    @overload
    async def submit(
        self, task: Literal["segment"], items: Sequence[FileInput], /, *, result_type: None = None, **params: object
    ) -> AsyncJob[SegmentResult]: ...

    @overload
    async def submit(
        self, task: Literal["ocr"], items: Sequence[FileInput], /, *, result_type: None = None, **params: object
    ) -> AsyncJob[OcrResult]: ...

    @overload
    async def submit(
        self, task: Literal["transcribe"], items: Sequence[FileInput], /, *, result_type: None = None, **params: object
    ) -> AsyncJob[TranscribeResult]: ...

    @overload
    async def submit(
        self, task: Literal["classify"], items: Sequence[object], /, *, result_type: None = None, **params: object
    ) -> AsyncJob[ClassifyResult]: ...

    @overload
    async def submit(
        self, task: Literal["embeddings"], items: Sequence[str], /, *, result_type: None = None, **params: object
    ) -> AsyncJob[EmbeddingsResult]: ...

    @overload
    async def submit(
        self, task: Literal["ner"], items: Sequence[str], /, *, result_type: None = None, **params: object
    ) -> AsyncJob[NerResult]: ...

    @overload
    async def submit(
        self,
        task: Literal["rerank"],
        items: Sequence[Mapping[str, object]],
        /,
        *,
        result_type: None = None,
        **params: object,
    ) -> AsyncJob[RerankResult]: ...

    @overload
    async def submit(
        self, task: Literal["predict"], items: Sequence[object], /, *, result_type: None = None, **params: object
    ) -> AsyncJob[PredictResult]: ...

    @overload
    async def submit(
        self, task: str, items: Sequence[object], /, *, result_type: None = None, **params: object
    ) -> AsyncJob[Result]: ...

    @overload
    async def submit[ResultT: Result](
        self, task: str, items: Sequence[object], /, *, result_type: type[ResultT], **params: object
    ) -> AsyncJob[ResultT]: ...

    async def submit(
        self, task: str, items: Sequence[object], /, *, result_type: type[Result] | None = None, **params: object
    ) -> AsyncJob[Result]:
        """Send inputs as a background job, without waiting for the results.

        The server has to run with ``--jobs-dir``. It computes the job while
        it has nothing more urgent to do, and keeps it over a restart.

        Parameters
        ----------
        task : str
            Task of the model, such as ``"ocr"``.
        items : Sequence[object]
            Inputs in the forms the method of the task accepts; for a task of
            your own, those of ``infer``.
        result_type : type[Result] | None
            Class of each result. By default the one of the task's method.
        **params : object
            Parameters of the model.

        Returns
        -------
        AsyncJob[Result]
            The job; its ``wait`` returns the results.
        """
        inputs, kind = _job_inputs(task, items), result_type or _RESULT_TYPES.get(task, Result)
        payload = await anyio.to_thread.run_sync(build_payload, inputs, params, True)
        content = await self._request("POST", f"/v1/{quote(task, safe='')}", payload, is_repeatable=False)
        return AsyncJob(content, kind, self._request, self._sleep)

    @overload
    async def job(self, job_id: str, /, *, result_type: None = None) -> AsyncJob[Result]: ...

    @overload
    async def job[ResultT: Result](self, job_id: str, /, *, result_type: type[ResultT]) -> AsyncJob[ResultT]: ...

    async def job(self, job_id: str, /, *, result_type: type[Result] | None = None) -> AsyncJob[Result]:
        """Find a background job again, for example after a restart of the program.

        Parameters
        ----------
        job_id : str
            Its ``id``.
        result_type : type[Result] | None
            Class of each result, such as ``OcrResult``. Without it, any
            fields are accepted.

        Returns
        -------
        AsyncJob[Result]
            The job in its current state.
        """
        content = await self._request("GET", job_path(job_id))
        return AsyncJob(content, result_type or Result, self._request, self._sleep)

    async def models(self) -> list[ModelInfo]:
        """List the models of the server; an anybatch server runs one.

        Returns
        -------
        list[ModelInfo]
            Name and task of each model.
        """
        return parse_models(await self._request("GET", _MODELS_PATH))

    async def _embed(self, texts: Sequence[str], params: Mapping[str, object]) -> list[EmbeddingsResult]:
        """Get vectors as base64, or as numbers from a model that has only those.

        Base64 is several times shorter than numbers in JSON and holds the
        same 32-bit floats.

        Parameters
        ----------
        texts : Sequence[str]
            The texts.
        params : Mapping[str, object]
            Parameters of the model.

        Returns
        -------
        list[EmbeddingsResult]
            One result for each text, in order.

        Raises
        ------
        BadRequestError
            If the server refused the request for another reason.
        """
        if not self._asks_compact_vectors or _VECTOR_FORMAT in params:
            return await self._run("embeddings", texts, params, EmbeddingsResult)
        try:
            return await self._run("embeddings", texts, {**params, **_COMPACT_VECTORS}, EmbeddingsResult)
        except BadRequestError as exc:
            # A model of the user's own need not have the parameter.
            if _VECTOR_FORMAT not in exc.message:
                raise
        results = await self._run("embeddings", texts, params, EmbeddingsResult)
        self._asks_compact_vectors = False
        return results

    async def _run[ResultT: Result](
        self,
        task: str,
        inputs: Sequence[object],
        params: Mapping[str, object],
        result_type: type[ResultT],
        expected: int | None = None,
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
        expected : int | None
            Number of results, if it is not that of the inputs.

        Returns
        -------
        list[ResultT]
            The results, in order.
        """
        if any(isinstance(item, PathLike) for item in inputs):
            # Reading files from a disk would stall the event loop.
            payload = await anyio.to_thread.run_sync(build_payload, inputs, params)
        else:
            # The switch to a thread costs more than encoding a row.
            payload = build_payload(inputs, params)
        content = await self._request("POST", f"/v1/{quote(task, safe='')}", payload)
        return parse_results(content, task, expected or len(inputs), result_type)

    async def _request(
        self, method: str, path: str, payload: Payload | None = None, *, is_repeatable: bool = True
    ) -> bytes:
        """Send a request, repeating it after a passing error.

        Parameters
        ----------
        method : str
            HTTP method.
        path : str
            Path below the address of the server.
        payload : Payload | None
            Body, if there is one.
        is_repeatable : bool
            Whether the server may get the request twice.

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
                delay = self._delay_after_error(attempt, exc, is_repeatable=is_repeatable)
            else:
                if response.status_code in (200, 202):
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


def _job_inputs(task: str, items: Sequence[object]) -> Sequence[object]:
    """Read strings as paths where the method of the task does.

    Parameters
    ----------
    task : str
        Task of the model.
    items : Sequence[object]
        Inputs from the caller.

    Returns
    -------
    Sequence[object]
        Inputs for ``build_payload``.
    """
    # The overloads of submit() ask for files here; anything else makes Path
    # raise a TypeError.
    return as_files(cast(Sequence[FileInput], items)) if task in _FILE_TASKS else items
