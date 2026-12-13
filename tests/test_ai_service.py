"""recommend() with a fake ranker: the AI path, every failure ending in the fallback, the
cache and the logs. No network. Edge cases P3-01, P3-10, P3-12, P3-19 to P3-31 and P0-03.
"""

from __future__ import annotations

import logging
from dataclasses import replace

import pytest
from helpers import SETTINGS, FakeRanker, dataset, many, prefs, reply, rest

from recommender import service
from recommender.cache import ResultCache, make_cache_key
from recommender.config import load_settings
from recommender.llm import LLMFailure, LLMReply
from recommender.models import RecommendationResponse
from recommender.prompting import PROMPT_VERSION
from recommender.service import recommend

KEY = "gsk_this_must_never_reach_a_log_0123456789"
KEYED = replace(SETTINGS, groq_api_key=KEY)


# --- Fakes (FakeRanker and reply live in helpers.py) ---------------------------


IDS = [f"r_{i:04d}" for i in range(8)]


@pytest.fixture
def ds():
    # Eight medium-priced Indiranagar restaurants; better rated ones come first in the pre-ranking.
    return dataset([rest(f"Place {i}", rating=4.6 - i * 0.1, votes=500) for i in range(8)])


def ask(ds, ranker, *, cache=None, settings=KEYED, **kw):
    cache = cache if cache is not None else ResultCache()
    return recommend(prefs(**kw), dataset=ds, settings=settings, ranker=ranker, cache=cache), cache


def fallback_picks(ds, **kw):
    return recommend(prefs(**kw), dataset=ds, settings=SETTINGS, use_ai=False)


# --- The AI path -----------------------------------------------------------------------


def test_ai_answer_is_returned_in_the_models_order(ds):
    fake = FakeRanker(reply(["r_0003", "r_0000", "r_0005", "r_0001", "r_0002"]))
    response, _ = ask(ds, fake)
    assert response.status == "ok" and response.source == "ai" and response.fallback_reason is None
    assert [p.restaurant.id for p in response.picks] == ["r_0003", "r_0000", "r_0005", "r_0001", "r_0002"]
    assert [p.rank for p in response.picks] == [1, 2, 3, 4, 5]
    assert response.picks[0].explanation == "r_0003 suits you."
    assert response.picks[0].restaurant.name == "Place 3" and response.picks[0].restaurant.rating == 4.3  # data
    assert response.summary == "A fine shortlist." and response.candidates_considered == 8
    assert not response.from_cache


def test_usage_is_reported(ds):
    response, _ = ask(ds, FakeRanker(reply(IDS[:5], prompt=4100, out=3000, reasoning=2500)))
    u = response.usage
    assert (u.calls, u.prompt_tokens, u.completion_tokens, u.reasoning_tokens) == (1, 4100, 3000, 2500)
    assert u.model == "openai/gpt-oss-120b" and u.latency_seconds == 6.0


def test_the_prompt_carries_the_candidates_and_not_the_key(ds):
    fake = FakeRanker(reply(IDS[:5]))
    ask(ds, fake)
    (call,) = fake.calls
    assert "Return exactly 5 picks." in call["user"] and "r_0000" in call["user"]
    assert KEY not in call["system"] + call["user"]
    assert call["transport_retries"] is None  # the first call keeps the client's own retries


def test_one_candidate_asks_for_one_pick(ds):  # P3-01
    single = dataset([rest("Only One")])
    fake = FakeRanker(reply(["r_0000"], summary="One option."))
    response, _ = ask(single, fake)
    assert "Return exactly 1 pick." in fake.calls[0]["user"]
    assert response.source == "ai" and [p.restaurant.name for p in response.picks] == ["Only One"]


def test_fewer_candidates_than_n_asks_for_that_many(ds):
    small = dataset(many(3))
    fake = FakeRanker(reply(["r_0002", "r_0001", "r_0000"]))
    response, _ = ask(small, fake)
    assert "Return exactly 3 picks." in fake.calls[0]["user"] and len(response.picks) == 3


def test_relaxations_and_caveats_still_come_from_the_data():
    rows = [rest("Strict", rating=4.2), rest("Relaxed", rating=3.8, votes=300)]
    response, _ = ask(dataset(rows), FakeRanker(reply(["r_0001", "r_0000"])), min_rating=4.0)
    assert response.source == "ai" and response.relaxations
    relaxed = response.picks[0]
    assert relaxed.restaurant.name == "Relaxed" and relaxed.caveats  # P3-18: the caveat is on the card


def test_ai_picks_the_model_dropped_are_fixed_by_validation(ds):
    # Two of five ids are made up: 3 of 5 survive (at least half), the answer is used, the summary replaced.
    response, _ = ask(ds, FakeRanker(reply(["r_0000", "r_bad1", "r_0001", "r_bad2", "r_0002"], summary="Ghost is best.")))
    assert response.source == "ai" and len(response.picks) == 3
    assert "Ghost" not in response.summary


# --- Failures end in the fallback -------------------------------------------------------


def assert_fallback(response, ds, reason, **kw):
    expected = fallback_picks(ds, **kw)
    assert response.status == "ok" and response.source == "fallback" and response.fallback_reason == reason
    assert [p.restaurant.id for p in response.picks] == [p.restaurant.id for p in expected.picks]
    assert [p.explanation for p in response.picks] == [p.explanation for p in expected.picks]
    assert response.candidates_considered == expected.candidates_considered


@pytest.mark.parametrize(
    "reason",
    ["timeout", "connection", "rate_limit", "server_error", "auth", "bad_request", "request_too_large", "api_error"],
)
def test_api_failures_fall_back_without_a_second_call(ds, reason):  # P3-23 to P3-26, P0-03
    fake = FakeRanker(LLMFailure(reason, "x", latency_seconds=2.0), reply(IDS[:5]))
    response, cache = ask(ds, fake)
    assert_fallback(response, ds, reason)
    assert len(fake.calls) == 1  # these are not worth another request
    assert len(cache) == 0  # P3-28
    assert response.usage.calls == 1 and response.usage.latency_seconds == 2.0


def test_unexpected_exception_falls_back(ds):
    response, cache = ask(ds, FakeRanker(RuntimeError("a bug")))
    assert_fallback(response, ds, "unexpected") and len(cache) == 0


@pytest.mark.parametrize("reason", ["truncated", "empty", "invalid_output"])
def test_bad_answers_are_retried_once_then_succeed(ds, reason):  # P3-21, P3-22
    failure = LLMFailure(reason, "x", prompt_tokens=4000, completion_tokens=8000, latency_seconds=9.0)
    fake = FakeRanker(failure, reply(IDS[:5]))
    response, cache = ask(ds, fake)
    assert response.source == "ai" and len(fake.calls) == 2
    assert [c["transport_retries"] for c in fake.calls] == [None, 0]  # the retry adds no transport retries
    assert len(cache) == 1
    # The failed call's cost is counted too.
    assert response.usage.calls == 2 and response.usage.prompt_tokens == 8000 and response.usage.completion_tokens == 11000


@pytest.mark.parametrize("reason", ["truncated", "empty", "invalid_output"])
def test_bad_answers_twice_fall_back(ds, reason):
    fake = FakeRanker(LLMFailure(reason, "x"), LLMFailure(reason, "x"), reply(IDS[:5]))
    response, cache = ask(ds, fake)
    assert_fallback(response, ds, reason) and len(fake.calls) == 2 and len(cache) == 0


def test_empty_picks_are_retried_then_fall_back(ds):  # P3-10
    fake = FakeRanker(reply([]), reply([]))
    response, cache = ask(ds, fake)
    assert_fallback(response, ds, "too_few_picks") and len(fake.calls) == 2 and len(cache) == 0


def test_fewer_than_half_valid_is_retried_then_falls_back(ds):  # P3-12
    bad = reply(["r_0000", "r_x1", "r_x2", "r_x3", "r_x4"])  # 1 of 5 valid
    fake = FakeRanker(bad, bad)
    response, _ = ask(ds, fake)
    assert_fallback(response, ds, "too_few_picks") and len(fake.calls) == 2


def test_a_good_second_answer_replaces_a_bad_first(ds):
    fake = FakeRanker(reply(["r_x1", "r_x2", "r_x3", "r_x4", "r_x5"]), reply(IDS[:5]))
    response, cache = ask(ds, fake)
    assert response.source == "ai" and len(response.picks) == 5 and response.usage.calls == 2 and len(cache) == 1


def test_a_failed_retry_after_a_bad_answer_reports_the_latest_reason(ds):
    fake = FakeRanker(reply([]), LLMFailure("timeout", "x"))
    response, _ = ask(ds, fake)
    assert_fallback(response, ds, "timeout") and len(fake.calls) == 2


def test_fallback_results_match_phase_two_exactly(ds):
    kw = dict(extras=["family_friendly"], free_text="a quiet place")
    response, _ = ask(ds, FakeRanker(LLMFailure("timeout", "x")), **kw)
    assert_fallback(response, ds, "timeout", **kw)


# --- No key, AI switched off -------------------------------------------------------------


def test_no_key_means_fallback_without_a_client(ds, monkeypatch):
    monkeypatch.setattr(service, "_default_ranker", lambda settings: None)
    response = recommend(prefs(), dataset=ds, settings=SETTINGS, cache=ResultCache())
    assert_fallback(response, ds, "not_configured") and response.usage is None


def test_use_ai_false_never_calls_the_ranker(ds):
    fake = FakeRanker(reply(IDS[:5]))
    response = recommend(prefs(), dataset=ds, settings=KEYED, ranker=fake, cache=ResultCache(), use_ai=False)
    assert_fallback(response, ds, "ai_disabled") and fake.calls == []


def test_default_ranker_is_only_built_with_a_key():
    service._default_ranker.cache_clear()
    assert service._default_ranker(SETTINGS) is None
    built = service._default_ranker(KEYED)
    assert built is not None and service._default_ranker(KEYED) is built  # one client, reused
    service._default_ranker.cache_clear()


# --- Early exits make no LLM call ---------------------------------------------------------


@pytest.mark.parametrize(
    "kw, status",
    [
        ({"location": "Mumbai"}, "city_not_covered"),
        ({"location": "Nowhereville"}, "unknown_location"),
        ({"cuisines": ["Klingon"]}, "unknown_cuisine"),
        ({"cuisines": ["Italian"]}, "no_matches"),
    ],
)
def test_no_llm_call_without_candidates(kw, status):
    # Italian exists, but only in Whitefield, so nothing matches Indiranagar even after relaxing.
    rows = [rest(f"Place {i}") for i in range(3)] + [rest("Bella", location="Whitefield", cuisines=["Italian"])]
    fake = FakeRanker(reply(IDS[:5]))
    response, cache = ask(dataset(rows), fake, **kw)
    assert response.status == status and fake.calls == [] and len(cache) == 0


# --- The cache ------------------------------------------------------------------------------


def test_second_identical_request_is_served_from_the_cache(ds):  # P3-27
    fake = FakeRanker(reply(IDS[:5]))
    cache = ResultCache()
    first, _ = ask(ds, fake, cache=cache)
    second, _ = ask(ds, fake, cache=cache)
    assert len(fake.calls) == 1
    assert second.from_cache and not first.from_cache and second.usage is None
    assert [p.restaurant.id for p in second.picks] == [p.restaurant.id for p in first.picks]
    assert second.picks[0] is not first.picks[0]  # a copy, so callers cannot change what is cached


def test_changing_a_returned_response_does_not_change_the_cache(ds):
    cache = ResultCache()
    first, _ = ask(ds, FakeRanker(reply(IDS[:5])), cache=cache)
    first.picks.clear()
    first.summary = "tampered"
    again, _ = ask(ds, FakeRanker(), cache=cache)
    assert again.from_cache and len(again.picks) == 5 and again.summary == "A fine shortlist."
    again.picks.clear()
    assert len(ask(ds, FakeRanker(), cache=cache)[0].picks) == 5  # hits are copies too


def test_equivalent_preferences_share_a_cache_entry():  # P3-27
    ds = dataset([rest(f"Place {i}", cuisines=["North Indian", "Chinese"]) for i in range(6)])
    fake = FakeRanker(reply(IDS[:5]))
    cache = ResultCache()
    ask(ds, fake, cache=cache, location="Indiranagar", cuisines=["North Indian", "Chinese"], free_text="quiet  dinner")
    # Hits the cache even though no more steps are scripted: location in lower case, cuisines in another order.
    other, _ = ask(ds, fake, cache=cache, location="indiranagar", cuisines=["chinese", "north indian"], free_text=" Quiet dinner ")
    assert len(fake.calls) == 1 and other.from_cache


def test_different_preferences_do_not_share(ds):
    fake = FakeRanker(reply(IDS[:5]), reply(IDS[3:8]))
    cache = ResultCache()
    ask(ds, fake, cache=cache)
    ask(ds, fake, cache=cache, free_text="something else")
    assert len(fake.calls) == 2 and len(cache) == 2


def test_fallback_results_are_never_cached(ds):  # P3-28
    cache = ResultCache()
    outage = FakeRanker(LLMFailure("timeout", "x"))
    first, _ = ask(ds, outage, cache=cache)
    assert first.source == "fallback" and len(cache) == 0
    # The API recovers: the next identical request asks the model again and gets an AI answer.
    recovered = FakeRanker(reply(IDS[:5]))
    second, _ = ask(ds, recovered, cache=cache)
    assert second.source == "ai" and len(recovered.calls) == 1 and len(cache) == 1


def test_failed_early_exits_are_not_cached(ds):
    cache = ResultCache()
    ask(ds, FakeRanker(), cache=cache, location="Mumbai")
    assert len(cache) == 0


def test_cache_refuses_non_ai_responses():
    cache = ResultCache()
    assert not cache.put("k", RecommendationResponse(status="no_matches", message="x"))
    assert not cache.put("k", RecommendationResponse(status="ok", source="fallback"))
    assert cache.put("k", RecommendationResponse(status="ok", source="ai")) and len(cache) == 1


def test_cache_key_changes_with_everything_that_changes_the_answer():  # P3-29
    def key(p=None, **overrides):
        s = replace(KEYED, **overrides.pop("settings", {}))
        return make_cache_key(
            p or prefs(), "Indiranagar",
            dataset_version=overrides.pop("dataset_version", "v1"),
            prompt_version=overrides.pop("prompt_version", PROMPT_VERSION),
            settings=s,
        )

    base = key()
    assert key() == base
    variants = [
        key(dataset_version="v2"),
        key(prompt_version="999"),
        key(settings={"llm_model": "openai/gpt-oss-20b"}),
        key(settings={"llm_effort": "low"}),
        key(settings={"candidates_k": 10}),
        key(settings={"results_n": 3}),
        key(settings={"budget_medium_max": 800}),
        key(settings={"rating_prior_votes": 10.0}),
        key(settings={"include_review_snippets": True}),
        key(prefs(budget="high")),
        key(prefs(min_rating=4.0)),
        key(prefs(include_unrated=True)),
        key(prefs(extras=["family_friendly"])),
        key(prefs(free_text="quiet")),
        key(prefs(cuisines=["Italian"])),
    ]
    assert all(v != base for v in variants) and len(set(variants)) == len(variants)


def test_cache_key_ignores_what_does_not_change_the_answer():
    a = make_cache_key(prefs(), "Indiranagar", dataset_version="v1", prompt_version="1", settings=KEYED)
    b = make_cache_key(prefs(), "Indiranagar", dataset_version="v1", prompt_version="1",
                       settings=replace(KEYED, llm_timeout_seconds=5.0, log_free_text=True, groq_api_key="gsk_other"))
    assert a == b
    assert KEY not in repr(a)  # the key is never part of the cache key


def test_cache_evicts_the_least_recently_used_entry():  # P3-30
    cache = ResultCache(max_entries=2)
    ai = RecommendationResponse(status="ok", source="ai")
    cache.put("a", ai)
    cache.put("b", ai)
    assert cache.get("a") is not None  # "a" is now the most recently used
    cache.put("c", ai)
    assert cache.get("b") is None and cache.get("a") is not None and cache.get("c") is not None
    assert len(cache) == 2
    with pytest.raises(ValueError):
        ResultCache(max_entries=0)


def test_the_default_cache_follows_the_setting():
    one = service.default_cache(replace(SETTINGS, cache_max_entries=3))
    assert one.max_entries == 3 and service.default_cache(replace(SETTINGS, cache_max_entries=3)) is one
    assert service.default_cache(replace(SETTINGS, cache_max_entries=4)) is not one


# --- Logging (P3-20, P3-31) --------------------------------------------------------------------


def lines(caplog) -> str:
    return "\n".join(r.getMessage() for r in caplog.records)


def test_a_request_is_logged_with_model_and_tokens(ds, caplog):  # P3-20
    caplog.set_level(logging.INFO, logger="recommender.service")
    ask(ds, FakeRanker(reply(IDS[:5], prompt=4100, out=3000, reasoning=2500)))
    text = lines(caplog)
    assert "source=ai" in text and "model=openai/gpt-oss-120b" in text
    assert "prompt_tokens=4100" in text and "completion_tokens=3000" in text and "reasoning_tokens=2500" in text
    assert "cache_hit=False" in text


def test_a_cache_hit_is_logged(ds, caplog):
    cache = ResultCache()
    ask(ds, FakeRanker(reply(IDS[:5])), cache=cache)
    caplog.set_level(logging.INFO, logger="recommender.service")
    ask(ds, FakeRanker(), cache=cache)
    assert "cache_hit=True" in lines(caplog)


def test_free_text_is_logged_only_as_a_length(ds, caplog):  # P3-31
    caplog.set_level(logging.DEBUG, logger="recommender.service")
    secret = "my wife Priya's surprise party, call 9876543210"
    ask(ds, FakeRanker(reply(IDS[:5])), free_text=secret)
    ask(ds, FakeRanker(LLMFailure("timeout", "x")), free_text=secret + " v2")
    text = lines(caplog)
    assert "free_text_chars=" in text
    assert "Priya" not in text and "9876543210" not in text


def test_free_text_is_logged_when_enabled(ds, caplog):
    caplog.set_level(logging.INFO, logger="recommender.service")
    ask(ds, FakeRanker(reply(IDS[:5])), settings=replace(KEYED, log_free_text=True), free_text="birthday dinner")
    assert "free_text='birthday dinner'" in lines(caplog)


def test_the_api_key_never_appears_in_logs(ds, caplog):  # P3-31
    caplog.set_level(logging.DEBUG)
    for step in (reply(IDS[:5]), LLMFailure("auth", "401 invalid key"), RuntimeError("boom"), reply([])):
        steps = [step] if not isinstance(step, LLMReply) or step.result.picks else [step, step]
        ask(ds, FakeRanker(*steps), free_text=f"run {id(step)}")
    everything = "\n".join(r.getMessage() + (r.exc_text or "") for r in caplog.records)
    assert KEY not in everything and "gsk_" not in everything
    assert KEY not in repr(KEYED) and KEY not in str(KEYED)


def test_account_problems_log_at_error_and_outages_at_warning(ds, caplog):  # P0-03, P3-25
    caplog.set_level(logging.INFO, logger="recommender.service")
    ask(ds, FakeRanker(LLMFailure("bad_request", "wrong parameter")), free_text="a")
    ask(ds, FakeRanker(LLMFailure("auth", "bad key")), free_text="b")
    ask(ds, FakeRanker(LLMFailure("timeout", "slow")), free_text="c")
    ask(ds, FakeRanker(LLMFailure("rate_limit", "429")), free_text="d")
    by_reason = {
        r.getMessage().split("reason=")[1].split()[0]: r.levelno for r in caplog.records if "llm call failed" in r.getMessage()
    }
    assert by_reason == {
        "bad_request": logging.ERROR, "auth": logging.ERROR, "timeout": logging.WARNING, "rate_limit": logging.WARNING
    }


def test_a_dropped_pick_is_logged(ds, caplog):
    caplog.set_level(logging.INFO, logger="recommender.service")
    ask(ds, FakeRanker(reply(["r_0000", "r_gone", "r_0001", "r_0002", "r_0003"])))
    assert any("unknown_ids=1" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)


def test_settings_load_the_expected_defaults():
    s = load_settings({})
    assert s.llm_model == "openai/gpt-oss-120b" and s.llm_effort == "medium" and s.groq_api_key is None
