"""Make every new socket fail, so a test can prove that code stays offline."""

import contextlib
import socket
from collections.abc import Iterator
from unittest import mock


class SocketOpened(AssertionError):
    """Not an OSError, so no error handling of the code under test can hide it."""


@contextlib.contextmanager
def no_sockets() -> Iterator[None]:
    with (
        mock.patch.object(socket, "socket", side_effect=SocketOpened("a socket was opened")),
        mock.patch.object(socket, "getaddrinfo", side_effect=SocketOpened("a name was looked up")),
    ):
        yield
