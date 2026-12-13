"""Test-wide fixtures."""

import httpx
import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Unit tests never reach the network. Any HTTP request (Groq, Hugging Face) fails loudly.

    A test that really needs the network (none do) can opt out with @pytest.mark.live.
    """

    def blocked(self, request, **kwargs):
        raise AssertionError(f"network access attempted in a unit test: {request.method} {request.url}")

    monkeypatch.setattr(httpx.Client, "send", blocked)
