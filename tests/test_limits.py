"""The per-visitor AI allowance (docs/deployment-plan.md, V5)."""

from __future__ import annotations

import httpx

from recommender.limits import MemoryLimiter, UpstashLimiter, make_limiter, visitor_id


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_a_visitor_gets_the_allowance_per_window_and_then_a_fresh_one():
    clock = Clock()
    limiter = MemoryLimiter(2, window=100, clock=clock)
    assert [limiter.allow("a") for _ in range(3)] == [True, True, False]
    assert limiter.allow("b")  # someone else is unaffected
    clock.now += 100
    assert limiter.allow("a")


def test_a_zero_allowance_refuses_everyone():
    assert MemoryLimiter(0).allow("a") is False


def test_the_visitor_table_cannot_grow_without_limit():
    clock = Clock()
    limiter = MemoryLimiter(1, window=100, clock=clock, max_visitors=3)
    assert all(limiter.allow(v) for v in "abc")
    assert limiter.allow("d") is False  # full, and nobody is old enough to forget
    clock.now += 100
    assert limiter.allow("d")


def test_the_visitor_id_hides_the_address_and_uses_the_first_forwarded_one():
    a = visitor_id({"x-forwarded-for": "203.0.113.5, 10.0.0.1"})
    assert "203" not in a and len(a) == 16
    assert a == visitor_id({"x-forwarded-for": "203.0.113.5"}) != visitor_id({"x-forwarded-for": "203.0.113.6"})
    assert visitor_id({"x-real-ip": "203.0.113.5"}) == a
    assert visitor_id({}, "198.51.100.1") == visitor_id({"x-real-ip": "198.51.100.1"})


class FakeStore:
    """Plays Upstash's /pipeline: INCR counts per key; a scripted failure is raised as given."""

    def __init__(self, fail=None):
        self.counts: dict[str, int] = {}
        self.sent: list = []
        self.fail = fail

    def post(self, url, *, headers, json):
        self.sent.append((url, headers, json))
        if self.fail:
            raise self.fail
        key = json[0][1]
        self.counts[key] = self.counts.get(key, 0) + 1
        return httpx.Response(200, json=[{"result": self.counts[key]}, {"result": 1}], request=httpx.Request("POST", url))


def test_the_shared_store_counts_and_expires_the_key():
    store = FakeStore()
    limiter = UpstashLimiter("https://example.upstash.io/", "token", limit=2, client=store)
    assert [limiter.allow("v") for _ in range(3)] == [True, True, False]
    url, headers, commands = store.sent[0]
    assert url == "https://example.upstash.io/pipeline" and headers == {"Authorization": "Bearer token"}
    assert commands == [["INCR", "ai-search:v"], ["EXPIRE", "ai-search:v", 3600, "NX"]]


def test_when_the_shared_store_is_down_this_instance_counts_instead():
    limiter = UpstashLimiter("https://example.upstash.io", "token", limit=1, client=FakeStore(fail=httpx.ConnectError("down")))
    assert [limiter.allow("v") for _ in range(2)] == [True, False]


def test_the_shared_store_is_used_only_when_both_settings_are_there():
    assert isinstance(make_limiter(3, {}), MemoryLimiter)
    assert isinstance(make_limiter(3, {"UPSTASH_REDIS_REST_URL": "https://x"}), MemoryLimiter)
    assert isinstance(make_limiter(3, {"UPSTASH_REDIS_REST_URL": "https://x", "UPSTASH_REDIS_REST_TOKEN": "t"}), UpstashLimiter)
