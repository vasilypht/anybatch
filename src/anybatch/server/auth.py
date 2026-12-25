"""API keys: who may call ``/v1``, and under which name they appear in logs.

A server has either one shared key or a file with a key for every client::

    # clients.keys
    mobile-app: 3f9c...
    billing: 81d2...

The file is read again when it changes, because a restart to revoke one key
would load the model again and interrupt every other client. Keys never appear
in logs or error messages; a wrong line is reported by its number.
"""

import hashlib
import re
from pathlib import Path
from typing import Protocol, override

import structlog

SHARED_CLIENT = "shared"
"""Name in the logs of whoever uses the key from ``--api-key``."""

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# What an Authorization header can carry without quoting or encoding.
_KEY = re.compile(r"[!-~]+")

_logger = structlog.get_logger("anybatch.server")


class Authenticator(Protocol):
    """Decides who sent a request."""

    def identify(self, authorization: str) -> str | None:
        """Find the client behind an ``Authorization`` header.

        Parameters
        ----------
        authorization : str
            Value of the header, empty if it is missing.

        Returns
        -------
        str | None
            Name of the client, or ``None`` to reject the request.
        """
        ...


class SharedKey(Authenticator):
    """One key for all clients.

    Parameters
    ----------
    key : str
        The key.
    """

    def __init__(self, key: str) -> None:
        self._digest: bytes = _digest(key)

    @override
    def identify(self, authorization: str) -> str | None:
        """Compare the header with the key.

        Parameters
        ----------
        authorization : str
            Value of the header, empty if it is missing.

        Returns
        -------
        str | None
            :data:`SHARED_CLIENT`, or ``None`` if the key is wrong.
        """
        return SHARED_CLIENT if _header_digest(authorization) == self._digest else None


class KeyFile(Authenticator):
    """A key for every client, from a file that may change while serving.

    An edit applies from the next request on. If the new content is wrong or
    the file is gone, the keys read last stay valid and an error is logged:
    a typo must not lock out every client. The next request to ``/v1`` after
    an edit therefore logs either ``api_keys_reloaded`` or
    ``api_keys_not_reloaded``.

    Parameters
    ----------
    path : Path
        File in the format of :func:`parse_keys`.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        If its content is wrong.
    """  # noqa: DOC502  (raised by _read)

    def __init__(self, path: Path) -> None:
        self._path: Path = path
        self._version: tuple[int, ...] | None = self._current_version()
        self._clients: dict[bytes, str] = self._read()

    @override
    def identify(self, authorization: str) -> str | None:
        """Look the key up, after reading the file again if it changed.

        Parameters
        ----------
        authorization : str
            Value of the header, empty if it is missing.

        Returns
        -------
        str | None
            Name from the file, or ``None`` if the key is not in it.
        """
        # One stat per request takes microseconds, and unlike a timer it
        # leaves no window in which a revoked key still works.
        version = self._current_version()
        if version != self._version:
            # Remembered even if reading fails, to log each bad edit once.
            self._version = version
            self._reload()
        digest = _header_digest(authorization)
        return None if digest is None else self._clients.get(digest)

    def _reload(self) -> None:
        """Replace the keys, or keep them if the file cannot be used."""
        try:
            self._clients = self._read()
        except (OSError, ValueError) as exc:
            # The message is safe to log: it never quotes the file.
            _logger.error("api_keys_not_reloaded", reason=str(exc), hint="The previous keys are still valid.")
        else:
            _logger.info("api_keys_reloaded", clients=sorted(set(self._clients.values())))

    def _read(self) -> dict[bytes, str]:
        """Read the file.

        Returns
        -------
        dict[bytes, str]
            Client names by the digest of their key.

        Raises
        ------
        ValueError
            If the content is wrong; the message starts with the path.
        """
        try:
            return parse_keys(self._path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"{self._path}: {exc}") from exc

    def _current_version(self) -> tuple[int, ...] | None:
        """Describe the state of the file, to notice changes.

        Returns
        -------
        tuple[int, ...] | None
            Differs after every edit or replacement; ``None`` if there is no
            readable file. Links are followed, so the way Kubernetes updates
            mounted secrets is noticed too.
        """
        try:
            status = self._path.stat()
        except OSError:
            return None
        # ctime also changes with chmod, which may be how a file that could not
        # be read gets fixed.
        return status.st_ino, status.st_mtime_ns, status.st_ctime_ns, status.st_size


def parse_keys(text: str) -> dict[bytes, str]:
    r"""Read the lines of a key file.

    Each line is ``name: key``; empty lines and lines that start with ``#`` are
    skipped. A name may repeat, so that a client can switch to a new key while
    the old one still works.

    Parameters
    ----------
    text : str
        Content of the file.

    Returns
    -------
    dict[bytes, str]
        Client names by the SHA-256 digest of their key.

    Raises
    ------
    ValueError
        If a line is malformed, two clients have the same key, or there are no
        keys. The message has the number of the line but not its content.

    Examples
    --------
    >>> sorted(parse_keys("# clients\nmobile-app: k1\nbilling: k2").values())
    ['billing', 'mobile-app']
    """
    clients: dict[bytes, str] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, separator, key = (part.strip() for part in line.partition(":"))
        if not separator or not _NAME.fullmatch(name) or not _KEY.fullmatch(key):
            raise ValueError(
                f"line {number}: expected 'name: key', the name of letters, digits, '.', '_', '-', "
                + "and the key without spaces."
            )
        if clients.setdefault(_digest(key), name) != name:
            raise ValueError(f"line {number}: another client already has this key.")
    if not clients:
        raise ValueError("no keys; add a line such as 'mobile-app: <key>'.")
    return clients


def _header_digest(authorization: str) -> bytes | None:
    """Take the key out of a header.

    Parameters
    ----------
    authorization : str
        Value of the header.

    Returns
    -------
    bytes | None
        Digest of the key, or ``None`` if the header is not ``Bearer <key>``.
    """
    scheme, _, key = authorization.partition(" ")
    return _digest(key) if scheme == "Bearer" and key else None


def _digest(key: str) -> bytes:
    """Hash a key, so that comparing it does not leak it through timing.

    An ordinary comparison stops at the first difference, but how much of a
    digest matches tells nothing about the key. This also allows a dict lookup
    instead of comparing with every key in turn.

    Parameters
    ----------
    key : str
        The key.

    Returns
    -------
    bytes
        SHA-256 digest.
    """
    return hashlib.sha256(key.encode()).digest()
