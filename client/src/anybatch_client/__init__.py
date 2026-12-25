"""Python client for anybatch servers.

``Client`` blocks, ``AsyncClient`` is awaited; otherwise they are the same.
"""

from anybatch_client.client import AsyncClient, Client
from anybatch_client.errors import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    ClientError,
    InvalidResponseError,
    NotFoundError,
    OverloadedError,
    PermissionDeniedError,
    ServerError,
)
from anybatch_client.params import ClassifyParams, DetectParams, OcrParams, SegmentParams
from anybatch_client.results import (
    ClassifyResult,
    ClassScore,
    Detection,
    DetectResult,
    ModelInfo,
    OcrLine,
    OcrResult,
    PolygonMask,
    PredictResult,
    ResponseInfo,
    Result,
    RleMask,
    Segment,
    SegmentResult,
    Timings,
    Usage,
)

__all__ = [
    "APIConnectionError",
    "APIStatusError",
    "APITimeoutError",
    "AsyncClient",
    "AuthenticationError",
    "BadRequestError",
    "ClassScore",
    "ClassifyParams",
    "ClassifyResult",
    "Client",
    "ClientError",
    "DetectParams",
    "DetectResult",
    "Detection",
    "InvalidResponseError",
    "ModelInfo",
    "NotFoundError",
    "OcrLine",
    "OcrParams",
    "OcrResult",
    "OverloadedError",
    "PermissionDeniedError",
    "PolygonMask",
    "PredictResult",
    "ResponseInfo",
    "Result",
    "RleMask",
    "Segment",
    "SegmentParams",
    "SegmentResult",
    "ServerError",
    "Timings",
    "Usage",
]
