"""An engine with a process of its own: ``--engine process``, ``--api-server-count``.

This process loads the model and starts one or more API servers as its children::

    clients ──> port 8000 ──┬──> API server 1 ──socket pair──┐
                            ├──> API server 2 ──socket pair──┼──> engine (this process)
                            └──> API server 3 ──socket pair──┘

HTTP, JSON, and the checks of API keys then have CPU cores of their own, and
batches still form from the requests of all clients. The children import
neither the model nor its libraries.

Every process depends on the others, so the end of one ends the server: with
an API server gone, its share of the connections would be refused, and without
the engine there is nothing to serve. Whoever runs the server restarts it.
"""

import asyncio
import signal
import socket
import sys
from asyncio.subprocess import Process
from collections.abc import Sequence
from contextlib import suppress

import structlog

from anybatch.server.backend import ApiSetup, BackendHost, LocalBackend
from anybatch.server.logs import LogLevel, exception_field

_logger = structlog.get_logger("anybatch.server")


def run_processes(backend: LocalBackend, setup: ApiSetup, count: int) -> None:
    """Serve a backend from API servers in other processes until told to stop.

    Parameters
    ----------
    backend : LocalBackend
        Backend that is not started yet.
    setup : ApiSetup
        Its description.
    count : int
        Number of API servers.

    Raises
    ------
    SystemExit
        With status 1 if the port is taken, the model does not load, or one of
        the processes ends by itself.
    """
    if not asyncio.run(_serve(backend, setup, count)):
        raise SystemExit(1)


async def _serve(backend: LocalBackend, setup: ApiSetup, count: int) -> bool:
    """Start everything, wait, and stop everything.

    Parameters
    ----------
    backend : LocalBackend
        Backend that is not started yet.
    setup : ApiSetup
        Its description.
    count : int
        Number of API servers.

    Returns
    -------
    bool
        Whether the server ran and was stopped from outside.
    """
    try:
        # Before the model loads, to learn early that the port is taken.
        listeners = bind_listeners(setup.config.host, setup.config.port, count)
    except OSError as exc:
        _logger.error("port_not_available", host=setup.config.host, port=setup.config.port, reason=exc.strerror)
        return False
    try:
        await backend.start()
    except Exception as exc:
        # The operator needs the reason, and no client has sent anything yet.
        _logger.error("startup_failed", reason=str(exc), **exception_field(exc))
        return False
    signals: asyncio.Queue[None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    for number in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(number, signals.put_nowait, None)
    address, port = listeners[0].getsockname()[:2]
    ready = asyncio.Semaphore(0)
    host = BackendHost(backend, setup, with_messages=setup.config.log_level is LogLevel.DEBUG, on_ready=ready.release)
    servers: list[Process] = []
    try:
        for listener in listeners:
            servers.append(await _start_api_server(host, listener))
        announcing = asyncio.create_task(_announce(ready, count, address, port))
        stop = asyncio.create_task(signals.get())
        ends = [asyncio.create_task(server.wait()) for server in servers]
        _ = await asyncio.wait([stop, *ends], return_when=asyncio.FIRST_COMPLETED)
        if not stop.done():
            code = next(end.result() for end in ends if end.done())
            _logger.error("api_server_exited", exit_code=code, hint="The other processes are stopped too.")
        is_told = stop.done()
        # A task left waiting would take the signal meant for a quicker end.
        _ = stop.cancel()
        _ = announcing.cancel()
        return is_told
    finally:
        await _stop_api_servers(servers, signals)
        await backend.stop()


async def _announce(ready: asyncio.Semaphore, count: int, address: str, port: int) -> None:
    """Log the address once every API server accepts connections.

    Parameters
    ----------
    ready : asyncio.Semaphore
        Released by each API server that does.
    count : int
        Number of API servers.
    address : str
        Address they listen on.
    port : int
        Port they listen on.
    """
    for _ in range(count):
        _ = await ready.acquire()
    url = f"http://[{address}]:{port}" if ":" in address else f"http://{address}:{port}"
    _logger.info("server_started", url=url, api_servers=count)


async def _start_api_server(host: BackendHost, listener: socket.socket) -> Process:
    """Start an API server and connect it to the backend.

    Parameters
    ----------
    host : BackendHost
        What it calls.
    listener : socket.socket
        Bound socket. Closed here once the child has it: a copy left open
        would keep taking connections that nobody serves.

    Returns
    -------
    Process
        The child.
    """
    ours, theirs = socket.socketpair()
    await host.new_channel().open(ours)
    with listener, theirs:
        descriptors = (theirs.fileno(), listener.fileno())
        return await asyncio.create_subprocess_exec(
            sys.executable,
            # Without it, files in the current directory could hide modules.
            "-P",
            "-m",
            "anybatch.server.api_process",
            *map(str, descriptors),
            pass_fds=descriptors,
            # Ctrl+C reaches every process of a terminal's group; the children
            # must stop when this process says so, not all at once.
            start_new_session=True,
        )


async def _stop_api_servers(servers: Sequence[Process], signals: "asyncio.Queue[None]") -> None:
    """Let the API servers answer the requests they have, then exit.

    Parameters
    ----------
    servers : Sequence[Process]
        Children; some may have ended.
    signals : asyncio.Queue[None]
        Gets an item for each signal to this process. One more signal ends the
        children at once.
    """
    for server in servers:
        with suppress(ProcessLookupError):
            server.terminate()
    ended = asyncio.gather(*(server.wait() for server in servers))
    impatient = asyncio.create_task(signals.get())
    _ = await asyncio.wait([ended, impatient], return_when=asyncio.FIRST_COMPLETED)
    if not ended.done():
        for server in servers:
            with suppress(ProcessLookupError):
                server.kill()
    _ = impatient.cancel()
    _ = await ended


def bind_listeners(host: str, port: int, count: int) -> list[socket.socket]:
    """Reserve a port for several processes. Nothing listens on it yet.

    On Linux each process gets a socket of its own, and the system spreads new
    connections evenly over them. With one shared socket, whoever wakes up
    first takes all that are waiting. Other systems do not spread, so there
    the processes share.

    Parameters
    ----------
    host : str
        Address to listen on.
    port : int
        Port; 0 for any free one.
    count : int
        Number of processes.

    Returns
    -------
    list[socket.socket]
        One bound socket for each process.

    Raises
    ------
    OSError
        If the address is not available.
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    first = _bind(family, host, port, is_shared=False)
    if sys.platform != "linux":
        return [first, *(first.dup() for _ in range(count - 1))]
    # The first one proves that the port is free: with SO_REUSEPORT, a second
    # server of the same user would silently share it.
    port = first.getsockname()[1]
    first.close()
    return [_bind(family, host, port, is_shared=True) for _ in range(count)]


def _bind(family: socket.AddressFamily, host: str, port: int, *, is_shared: bool) -> socket.socket:
    """Create a bound socket.

    Parameters
    ----------
    family : socket.AddressFamily
        IPv4 or IPv6.
    host : str
        Address.
    port : int
        Port.
    is_shared : bool
        Whether other sockets of this user may use the same port.

    Returns
    -------
    socket.socket
        The socket.

    Raises
    ------
    OSError
        If the address is not available.
    """
    listener = socket.socket(family)
    try:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if is_shared:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        listener.bind((host, port))
    except OSError:
        listener.close()
        raise
    return listener
