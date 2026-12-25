"""The two ways a server can run, in process, for tests that must pass in both."""

import socket
from collections.abc import AsyncGenerator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import override

import httpx

from anybatch.config import ServerConfig
from anybatch.server.app import ServerSettings, create_backend_app
from anybatch.server.backend import ApiSetup, Backend, BackendHost, RemoteBackend

type ServeHttp = Callable[[Backend, ServerSettings], AbstractAsyncContextManager[httpx.AsyncClient]]


@asynccontextmanager
async def one_process(backend: Backend, settings: ServerSettings) -> AsyncGenerator[httpx.AsyncClient, None]:
    app = create_backend_app(backend, settings)
    transport = httpx.ASGITransport(app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://test") as client,
    ):
        yield client


@asynccontextmanager
async def api_servers(backend: Backend, settings: ServerSettings) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Two API servers that share the backend over sockets, asked in turns."""
    host = BackendHost(backend, ApiSetup.of(backend, ServerConfig(), settings.model_name))
    remotes: list[RemoteBackend] = []
    await backend.start()
    if settings.tracer is not None:
        settings.tracer.start()
    try:
        for _ in range(2):
            ours, theirs = socket.socketpair()
            await host.new_channel().open(ours)
            remotes.append(await RemoteBackend.connect(theirs))
        transports = [httpx.ASGITransport(create_backend_app(remote, settings)) for remote in remotes]
        async with httpx.AsyncClient(transport=_InTurns(transports), base_url="http://test") as client:
            yield client
    finally:
        if settings.tracer is not None:
            await settings.tracer.stop()
        for remote in remotes:
            await remote.stop()
        await backend.stop()


class _InTurns(httpx.AsyncBaseTransport):
    """Sends every request to the next of several applications."""

    def __init__(self, transports: list[httpx.ASGITransport]) -> None:
        self._transports: list[httpx.ASGITransport] = transports

    @override
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self._transports.append(self._transports.pop(0))
        return await self._transports[-1].handle_async_request(request)
