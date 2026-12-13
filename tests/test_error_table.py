"""Architecture.md section 7 (error handling), one test per row, end to end (Phase 6, P6-04, P6-05).

Each test runs `recommend()` with the real `GroqRanker` over a scripted fake client, so the retries,
the failure classification, the validation and the fallback all take part. The rows are in the order
of the table. Rows that live in the web app are checked in tests/test_app.py (named below).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

import groq
import httpx
import pytest
from helpers import SETTINGS, dataset, prefs, rest
from test_llm_validation import REQUEST, FakeClient, answer, completion, http_error

from recommender.cache import ResultCache
from recommender.config import RedactingFilter, redact
from recommender.llm import GroqRanker, LLMFailure
from recommender.service import recommend

KEY = "gsk_this_must_never_reach_a_log_0123456789"
KEYED = replace(SETTINGS, groq_api_key=KEY)
IDS = [f"r_{i:04d}" for i in range(8)]
GOOD = answer(*[(i, n) for n, i in enumerate(IDS[:5], start=1)])
ROWS = [rest(f"Place {i}", "Indiranagar", rating=4.6 - i * 0.1, votes=500) for i in range(8)]


def ask(*steps, settings=KEYED, rows=ROWS, **kw):
    """recommend() through a real GroqRanker whose client plays `steps`. Returns the response,
    the client (for its call count), the cache and the list of sleeps the ranker asked for."""
    client = FakeClient(*steps)
    sleeps: list[float] = []
    ranker = GroqRanker(settings, client=client, sleep=sleeps.append)
    cache = ResultCache()
    response = recommend(prefs(**kw), dataset=dataset(rows), settings=settings, ranker=ranker, cache=cache)
    return response, client, cache, sleeps


def assert_fallback(response, reason, cache):
    assert response.status == "ok" and response.source == "fallback" and response.fallback_reason == reason
    assert len(response.picks) == 5  # the user still gets a full answer
    assert len(cache) == 0  # fallback results are not cached


# Row 1: a city other than Bangalore
def test_row_other_city_says_only_bangalore_and_makes_no_call():
    response, client, cache, _ = ask(location="Mumbai")
    assert response.status == "city_not_covered" and "Only Bangalore is covered" in response.message
    assert client.calls == [] and len(cache) == 0


# Row 2: an unknown location
def test_row_unknown_location_suggests_up_to_three_close_names_and_makes_no_call():
    response, client, _, _ = ask(location="Indiranagr")
    assert response.status == "unknown_location" and client.calls == []
    assert 1 <= len(response.suggestions) <= 3 and any("Indiranagar" in s for s in response.suggestions)


# Row 3: no candidates even after relaxing
def test_row_no_candidates_says_what_to_loosen_and_makes_no_call():
    rows = [*ROWS, rest("Bella", "Whitefield", cuisines=["Italian"])]
    response, client, cache, _ = ask(rows=rows, cuisines=["Italian"])  # Italian exists, but not in Indiranagar
    assert response.status == "no_matches" and response.suggestions
    assert client.calls == [] and len(cache) == 0


# Row 4: timeout, dropped connection or server error
@pytest.mark.parametrize(
    "failure, reason",
    [
        (groq.APITimeoutError(request=REQUEST), "timeout"),
        (groq.APIConnectionError(request=REQUEST), "connection"),
        (http_error(groq.InternalServerError, 500), "server_error"),
        (http_error(groq.APIStatusError, 503), "server_error"),
    ],
)
def test_row_transport_failures_are_retried_once_then_fall_back(failure, reason):
    response, client, cache, sleeps = ask(failure, failure)
    assert_fallback(response, reason, cache)
    assert len(client.calls) == 2 and len(sleeps) == 1  # one retry (LLM_MAX_RETRIES=1), after a short pause


def test_row_a_transport_failure_that_clears_on_the_retry_gives_an_ai_answer():
    response, client, cache, _ = ask(groq.APITimeoutError(request=REQUEST), completion(GOOD))
    assert response.source == "ai" and len(client.calls) == 2 and len(cache) == 1


def test_row_the_retry_count_is_configurable():
    failure = groq.APITimeoutError(request=REQUEST)
    _, client, _, _ = ask(failure, settings=replace(KEYED, llm_max_retries=0))
    assert len(client.calls) == 1
    _, client, _, _ = ask(*[failure] * 3, settings=replace(KEYED, llm_max_retries=2))
    assert len(client.calls) == 3


# Row 5: rate limited
def test_row_a_429_falls_back_at_once_and_never_waits_for_retry_after():
    limited = groq.RateLimitError(
        "slow down", response=httpx.Response(429, headers={"retry-after": "60"}, request=REQUEST), body=None
    )
    response, client, cache, sleeps = ask(limited, completion(GOOD))
    assert_fallback(response, "rate_limit", cache)
    assert len(client.calls) == 1 and sleeps == []


# Row 6: rejected key or bad request
@pytest.mark.parametrize(
    "failure, reason",
    [
        (http_error(groq.AuthenticationError, 401), "auth"),
        (http_error(groq.PermissionDeniedError, 403), "auth"),
        (http_error(groq.BadRequestError, 400), "bad_request"),
    ],
)
def test_row_account_problems_are_not_retried_and_are_logged_as_errors_without_the_key(failure, reason, caplog):
    caplog.set_level(logging.INFO)
    response, client, cache, sleeps = ask(failure, completion(GOOD))
    assert_fallback(response, reason, cache)
    assert len(client.calls) == 1 and sleeps == []
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert errors and reason in errors[0].getMessage()
    assert KEY not in "\n".join(r.getMessage() + (r.exc_text or "") for r in caplog.records)


# Row 7: an empty, cut-off or invalid answer
@pytest.mark.parametrize(
    "bad, reason",
    [
        (completion(None), "empty"),
        (completion(GOOD, finish="length"), "truncated"),
        (completion("this is not json"), "invalid_output"),
        (completion('{"summary": "x"}'), "invalid_output"),
    ],
)
def test_row_a_bad_answer_is_retried_once_then_falls_back(bad, reason):
    response, client, cache, _ = ask(bad, bad)
    assert_fallback(response, reason, cache)
    assert len(client.calls) == 2


def test_row_a_good_answer_after_a_bad_one_is_used():
    response, client, cache, _ = ask(completion("not json"), completion(GOOD))
    assert response.source == "ai" and len(client.calls) == 2 and len(cache) == 1


# Row 8: invalid or unknown IDs
def test_row_unknown_ids_are_dropped_and_the_rest_kept():
    mixed = answer(("r_0000", 1), ("r_0001", 2), ("r_0002", 3), ("made_up_9", 4), ("r_nope", 5))
    response, client, _, _ = ask(completion(mixed))
    assert response.source == "ai" and [p.restaurant.id for p in response.picks] == ["r_0000", "r_0001", "r_0002"]
    assert len(client.calls) == 1


def test_row_too_few_valid_ids_are_retried_once_then_fall_back():
    mostly_bad = answer(("r_0000", 1), ("x1", 2), ("x2", 3), ("x3", 4), ("x4", 5))
    response, client, cache, _ = ask(completion(mostly_bad), completion(mostly_bad))
    assert_fallback(response, "too_few_picks", cache)
    assert len(client.calls) == 2


# Row 9: no GROQ_API_KEY
def test_row_no_key_uses_the_rule_based_ranking_and_says_why_without_a_call():
    unkeyed = replace(SETTINGS, groq_api_key=None)
    client = FakeClient()
    cache = ResultCache()
    response = recommend(prefs(), dataset=dataset(ROWS), settings=unkeyed, cache=cache)
    assert response.source == "fallback" and response.fallback_reason == "not_configured"
    assert len(response.picks) == 5 and client.calls == [] and len(cache) == 0


def test_row_no_key_the_cli_shows_the_reason(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import recommend_cli

    assert "GROQ_API_KEY is not set" in recommend_cli._why("not_configured")


# Row 10: an unexpected error in the app
# tests/test_app.py::test_an_unexpected_error_shows_a_friendly_message_and_logs_details
# tests/test_app.py::test_streamlit_error_details_are_off


# --- Safety net: a key-shaped string never reaches a log (P6-04) ------------------------------------------------


def test_failure_messages_are_scrubbed_of_key_shaped_text():
    failure = LLMFailure("auth", f"Invalid API key {KEY} for this request")
    assert KEY not in failure.message and KEY not in str(failure) and "gsk_[removed]" in failure.message


def test_unexpected_errors_with_a_key_in_the_text_are_scrubbed_from_the_log(caplog):
    caplog.set_level(logging.DEBUG)
    caplog.handler.addFilter(RedactingFilter())
    response, *_ = ask(RuntimeError(f"bug while using {KEY}"))
    assert response.source == "fallback" and response.fallback_reason == "unexpected"
    text = "\n".join(r.getMessage() + (r.exc_text or "") for r in caplog.records) + caplog.text
    assert KEY not in text


def test_the_redacting_filter_scrubs_messages_arguments_and_tracebacks():
    logger = logging.getLogger("test.redaction")
    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(self.format(record))

    handler = Capture()
    handler.addFilter(RedactingFilter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        try:
            raise ValueError(f"inside {KEY}")
        except ValueError:
            logger.exception("failed with %s", KEY)
    finally:
        logger.removeHandler(handler)
    assert len(records) == 1
    assert KEY not in records[0] and "gsk_[removed]" in records[0] and "ValueError" in records[0]


def test_redact_leaves_ordinary_text_alone():
    text = "Rated 4.5 from 1,200 votes; ₹600 for two; gsk is not a key"
    assert redact(text) == text
