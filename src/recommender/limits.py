"""A per-visitor allowance of AI searches for the web API.

The Groq allowance is shared by everyone who uses the site (about 30 searches a day on the free tier), so
one visitor or script must not be able to spend it all. Over the limit a visitor still gets an answer, ranked
by rating (the caller turns the AI off for that search); nothing is refused.

A Vercel function has no memory shared between instances. `MemoryLimiter` counts per instance, which is a
brake and not a guarantee. With UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN set, `UpstashLimiter`
counts in one shared place instead (an untested path until it has run against a real Upstash database).
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import httpx

logger = logging.getLogger("recommender.limits")
WINDOW_SECONDS = 3600


class Limiter(Protocol):
    def allow(self, visitor: str) -> bool:
        """Count one AI search for `visitor` and say whether it is within the allowance."""
        ...


def visitor_id(headers: Mapping[str, str], fallback: str = "unknown") -> str:
    """A short hash of the visitor's address, so no address is stored or logged.

    Vercel sets x-forwarded-for to the real client address. Behind any other proxy that header can be
    forged, which only lets a visitor pick a different counter, and the per-instance limit still applies."""
    forwarded = headers.get("x-forwarded-for", "").split(",")[0].strip()
    address = forwarded or headers.get("x-real-ip", "").strip() or fallback
    return hashlib.sha256(address.encode("utf-8")).hexdigest()[:16]


class MemoryLimiter:
    """At most `limit` searches per visitor in any `window` seconds, counted in this process."""

    def __init__(self, limit: int, window: float = WINDOW_SECONDS, clock: Callable[[], float] = time.monotonic,
                 max_visitors: int = 5000):
        self.limit, self.window, self._clock, self._max = limit, window, clock, max_visitors
        self._seen: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, visitor: str) -> bool:
        if self.limit <= 0:
            return False
        now = self._clock()
        with self._lock:
            if len(self._seen) >= self._max and visitor not in self._seen:
                self._forget_old(now)
                if len(self._seen) >= self._max:  # still full: refuse new visitors rather than grow
                    return False
            times = self._seen.setdefault(visitor, deque())
            while times and now - times[0] >= self.window:
                times.popleft()
            if len(times) >= self.limit:
                return False
            times.append(now)
            return True

    def _forget_old(self, now: float) -> None:
        for key in [k for k, t in self._seen.items() if not t or now - t[-1] >= self.window]:
            del self._seen[key]


class UpstashLimiter:
    """The same allowance, counted in Upstash Redis (REST) so every instance shares it."""

    def __init__(self, url: str, token: str, limit: int, window: int = WINDOW_SECONDS,
                 client: Any | None = None, fallback: Limiter | None = None):
        self.url, self.limit, self.window = url.rstrip("/"), limit, window
        self._token = token
        self._client = client or httpx.Client(timeout=2.0)
        self._fallback = fallback or MemoryLimiter(limit, window)

    def allow(self, visitor: str) -> bool:
        if self.limit <= 0:
            return False
        key = f"ai-search:{visitor}"
        try:
            reply = self._client.post(
                f"{self.url}/pipeline",
                headers={"Authorization": f"Bearer {self._token}"},
                json=[["INCR", key], ["EXPIRE", key, self.window, "NX"]],
            )
            reply.raise_for_status()
            count = int(reply.json()[0]["result"])
        except Exception:  # the shared store is down: count here instead, never block a search on it
            logger.warning("the shared limit store did not answer; counting in this instance")
            return self._fallback.allow(visitor)
        return count <= self.limit


def make_limiter(limit: int, env: Mapping[str, str] | None = None) -> Limiter:
    env = os.environ if env is None else env
    url, token = (env.get("UPSTASH_REDIS_REST_URL") or "").strip(), (env.get("UPSTASH_REDIS_REST_TOKEN") or "").strip()
    if url and token:
        return UpstashLimiter(url, token, limit)
    return MemoryLimiter(limit)
