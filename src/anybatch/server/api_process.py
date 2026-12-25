"""An API server as a process of its own: ``python -m anybatch.server.api_process``.

Started only by :mod:`anybatch.server.processes`, with two inherited file
descriptors: a socket to the engine and the bound socket for clients. It asks
the engine for everything else.
"""

import asyncio
import socket
import sys
from typing import override

import structlog
import uvicorn

from anybatch.server.app import create_backend_app
from anybatch.server.backend import RemoteBackend
from anybatch.server.logs import configure_logging
from anybatch.serving import http_settings

_logger = structlog.get_logger("anybatch.server")


class _Server(uvicorn.Server):
    """Tells the engine's process when the port is open.

    Parameters
    ----------
    config : uvicorn.Config
        Settings of uvicorn.
    backend : RemoteBackend
        Connection to that process.
    """

    def __init__(self, config: uvicorn.Config, backend: RemoteBackend) -> None:
        super().__init__(config)
        self._backend: RemoteBackend = backend

    @override
    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        """Open the port.

        Parameters
        ----------
        sockets : list[socket.socket] | None
            Bound sockets.
        """
        await super().startup(sockets)
        if self.started:
            await self._backend.report_ready()


async def serve(connection: socket.socket, listener: socket.socket) -> bool:
    """Answer clients until told to stop or until the engine is gone.

    Parameters
    ----------
    connection : socket.socket
        Socket to the process of the engine.
    listener : socket.socket
        Bound socket for clients.

    Returns
    -------
    bool
        Whether the engine was there until the end.
    """
    backend = await RemoteBackend.connect(connection)
    setup = backend.setup
    configure_logging(setup.config.log_level, setup.config.log_format)
    app = create_backend_app(backend, http_settings(setup.config, setup.model_name))
    server = _Server(uvicorn.Config(app, log_config=None, access_log=False), backend)
    is_lost = False

    async def watch() -> None:
        """Stop when the connection to the engine ends."""
        nonlocal is_lost
        await backend.wait_lost()
        if not server.should_exit:
            is_lost = True
            _logger.error("engine_lost", hint="The process of the engine is gone.")
            server.should_exit = True

    watching = asyncio.create_task(watch())
    await server.serve(sockets=[listener])
    _ = watching.cancel()
    return not is_lost


def main() -> None:
    """Run the server on the descriptors given as arguments."""
    connection, listener = (socket.socket(fileno=int(argument)) for argument in sys.argv[1:])
    raise SystemExit(0 if asyncio.run(serve(connection, listener)) else 1)


if __name__ == "__main__":
    main()
