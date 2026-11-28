"""
Shared test configuration.

Project constraint: the suite must run offline, without Ollama, without SMTP and without
touching `data/`. Rather than trust everyone's discipline, the network is really cut during
the tests — a connection attempt fails with an explicit message rather than going off into
a timeout of several seconds.

We replace the connection methods, never the `socket.socket` class itself: the `ssl` module
inherits from that class and its import would break.
"""

import socket

import pytest


class NetworkBlockedError(AssertionError):
    """Raised when a test attempts an outgoing connection."""


@pytest.fixture(autouse=True)
def _network_cut(monkeypatch):
    """Cut the network for all tests, without exception."""

    def _refuse(*args, **kwargs):
        raise NetworkBlockedError(
            "network access attempted during the tests — the tests only cover pure "
            "functions; use hard-coded data rather than a real call"
        )

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", _refuse)
    monkeypatch.setattr(socket, "create_connection", _refuse)
    monkeypatch.setattr(socket, "getaddrinfo", _refuse)


@pytest.fixture(autouse=True)
def _paths_sandbox(tmp_path_factory, monkeypatch):
    """
    Keep the suite away from the real configuration and data folders.

    Path resolution (src/trendsonar/paths.py) falls back to the XDG folders of the user's home when the
    current directory holds no config/settings.yaml — a test that changes directory would
    otherwise read or write ~/.local/share/trendsonar. A TRENDSONAR_HOME exported in the shell
    would likewise point the tests at a real installation.
    """
    sandbox = tmp_path_factory.mktemp("xdg")
    monkeypatch.delenv("TRENDSONAR_HOME", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(sandbox / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(sandbox / "data"))
