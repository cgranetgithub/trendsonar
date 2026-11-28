"""
Check that the network guard of conftest.py is really active.

Without this test, a regression in conftest.py would go unnoticed: the tests would keep
passing, but nothing would prevent an accidental network call anymore.
"""

import socket

import pytest

from tests.conftest import NetworkBlockedError


def test_network_is_really_cut():
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("example.invalid", 80))


def test_dns_resolution_is_really_cut():
    with pytest.raises(NetworkBlockedError):
        socket.getaddrinfo("example.invalid", 80)
