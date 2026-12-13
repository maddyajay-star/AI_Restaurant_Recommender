"""Tests for the LLM layer, without network access (the conftest blocks it):
llm.py (schema, request, error mapping, retries) and validation.py (validate and merge).
Edge cases P3-07 to P3-18 and P3-21 to P3-26 (edge-case.md).

Responses are fake or hand-built from the SDK's own types, so the parsing is realistic.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import groq
import httpx
import pytest
from groq.types.chat import ChatCompletion
from helpers import SETTINGS, dataset, many, prefs, rest

from recommender import filtering, llm
from recommender.llm import (
    GroqRanker,
    LLMFailure,
    RankedPick,
    RecommendationResult,
    classify_exception,
    parse_response,
    strict_json_schema,
)
from recommender.models import Candidate
from recommender.validation import (
    MAX_EXPLANATION_CHARS,
    budget_amounts,
    find_number_mismatches,
    name_index,
    names_another,
    names_found,
    names_hidden,
    tidy_text,
    truncate_at_sentence,
    validate_and_merge,
)

REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
KEYED = replace(SETTINGS, groq_api_key="gsk_unit_test_key")


# --- Builders ------------------------------------------------------------------------


def completion(content, finish="stop", prompt=100, out=50, reasoning=20, model="openai/gpt-oss-120b") -> ChatCompletion:
    """A chat completion built from the SDK's own type."""
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": content}}],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": out,
                "total_tokens": prompt + out,
                "completion_tokens_details": {"reasoning_tokens": reasoning},
            },
        }
    )


def answer(*picks: tuple[str, int], summary="A good shortlist.") -> str:
    return json.dumps(
        {
            "summary": summary,
            "picks": [
                {"restaurant_id": i, "rank": r, "explanation": f"{i} fits.", "matched_preferences": ["budget"]}
                for i, r in picks
            ],
        }
    )


def http_error(cls, status: int, message="boom"):
    return cls(message, response=httpx.Response(status, request=REQUEST), body=None)


class FakeClient:
    """Stands in for groq.Groq: returns or raises the scripted steps in order."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if callable(step):  # a step that blocks, for the deadline tests
            return step()
        return step


def ranker(*steps, settings=KEYED, sleeps=None):
    client = FakeClient(*steps)
    return GroqRanker(settings, client=client, sleep=(sleeps.append if sleeps is not None else lambda s: None)), client


# --- Schema --------------------------------------------------------------------------


def test_strict_schema_is_flat_closed_and_fully_required():
    schema = strict_json_schema(RecommendationResult)
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text and '"title"' not in text and '"default"' not in text

    def check(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    check(schema)
    assert set(schema["properties"]) == {"summary", "picks"}
    assert set(schema["properties"]["picks"]["items"]["properties"]) == {
        "restaurant_id", "rank", "explanation", "matched_preferences"
    }  # no "caveats": those come from the data


# --- The request ---------------------------------------------------------------------


def test_request_parameters():
    gr, client = ranker(completion(answer(("r_1", 1))))
    reply = gr.rank("SYSTEM", "USER")
    (call,) = client.calls
    assert call["model"] == "openai/gpt-oss-120b"
    assert call["messages"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER"}]
    assert call["reasoning_effort"] == "medium"  # set explicitly
    assert call["include_reasoning"] is False
    assert call["max_completion_tokens"] == 8000
    fmt = call["response_format"]
    assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
    assert fmt["json_schema"]["name"] == "recommendation_result"
    assert fmt["json_schema"]["schema"] == strict_json_schema(RecommendationResult)
    assert reply.result.picks[0].restaurant_id == "r_1"


def test_settings_are_passed_through():
    custom = replace(KEYED, llm_model="openai/gpt-oss-20b", llm_effort="low", llm_max_completion_tokens=1234)
    gr, client = ranker(completion(answer(("r_1", 1))), settings=custom)
    gr.rank("s", "u")
    assert client.calls[0]["model"] == "openai/gpt-oss-20b"
    assert client.calls[0]["reasoning_effort"] == "low"
    assert client.calls[0]["max_completion_tokens"] == 1234


def test_real_client_has_explicit_timeout_and_no_sdk_retries():  # P3-23
    client = GroqRanker(replace(KEYED, llm_timeout_seconds=42.0))._get_client()
    assert client.timeout == 42.0
    assert client.max_retries == 0  # retries are done in GroqRanker.rank, which never retries a 429


def test_missing_key_fails_before_any_call():
    with pytest.raises(LLMFailure) as info:
        GroqRanker(SETTINGS).rank("s", "u")
    assert info.value.reason == "not_configured"


# --- Parsing the answer (P3-10, P3-21, P3-22) -----------------------------------------


def test_valid_answer_is_parsed_with_usage():
    reply = parse_response(completion(answer(("r_1", 1), ("r_2", 2)), prompt=4000, out=2900, reasoning=2400), 6.5)
    assert [p.restaurant_id for p in reply.result.picks] == ["r_1", "r_2"]
    assert (reply.prompt_tokens, reply.completion_tokens, reply.reasoning_tokens) == (4000, 2900, 2400)
    assert reply.model == "openai/gpt-oss-120b" and reply.latency_seconds == 6.5


def test_served_model_is_recorded():  # P3-20
    assert parse_response(completion(answer(("r_1", 1)), model="openai/gpt-oss-20b"), 1).model == "openai/gpt-oss-20b"


def test_truncated_answer_is_a_failure_worth_retrying():  # P3-21
    with pytest.raises(LLMFailure) as info:
        parse_response(completion('{"summary": "cut o', finish="length", out=8000), 9.0)
    failure = info.value
    assert failure.reason == "truncated" and failure.worth_retrying
    assert failure.completion_tokens == 8000  # the cost of the failed call is kept


@pytest.mark.parametrize("content", ["", "   ", None])
def test_empty_answer(content):  # P3-19: the request was declined or produced nothing
    with pytest.raises(LLMFailure) as info:
        parse_response(completion(content), 1)
    assert info.value.reason == "empty" and info.value.worth_retrying


def test_no_choices_is_empty():
    response = completion(answer(("r_1", 1)))
    response.choices = []
    with pytest.raises(LLMFailure, match="empty"):
        parse_response(response, 1)


def test_unexpected_finish_reason_is_empty():
    with pytest.raises(LLMFailure, match="empty"):
        parse_response(completion(answer(("r_1", 1)), finish="tool_calls"), 1)


@pytest.mark.parametrize(
    "content",
    [
        "not json at all",
        '{"summary": "x"}',  # picks missing
        '{"summary": "x", "picks": "none"}',
        '{"summary": "x", "picks": [{"restaurant_id": "r_1", "rank": "first", "explanation": "e", "matched_preferences": []}]}',
        '{"summary": "x", "picks": [], "extra": 1}',  # extra field: forbidden
        '{"summary": "x", "picks": [{"restaurant_id": "r_1", "rank": 1, "explanation": "e", "matched_preferences": [], "caveats": []}]}',
    ],
)
def test_invalid_output(content):  # P3-22
    with pytest.raises(LLMFailure) as info:
        parse_response(completion(content), 1)
    assert info.value.reason == "invalid_output" and info.value.worth_retrying


# --- API failures (P3-23 to P3-26, P0-03) ----------------------------------------------


@pytest.mark.parametrize(
    "exc, reason",
    [
        (groq.APITimeoutError(request=REQUEST), "timeout"),
        (groq.APIConnectionError(request=REQUEST), "connection"),  # P3-26
        (http_error(groq.RateLimitError, 429), "rate_limit"),  # P3-24
        (http_error(groq.InternalServerError, 500), "server_error"),
        (http_error(groq.APIStatusError, 503), "server_error"),
        (http_error(groq.APIStatusError, 529), "server_error"),
        (http_error(groq.AuthenticationError, 401), "auth"),  # P0-03
        (http_error(groq.PermissionDeniedError, 403), "auth"),
        (http_error(groq.BadRequestError, 400), "bad_request"),  # P3-25
        (http_error(groq.NotFoundError, 404), "bad_request"),
        (http_error(groq.UnprocessableEntityError, 422), "bad_request"),
        (http_error(groq.APIStatusError, 413), "request_too_large"),
        (http_error(groq.APIStatusError, 418), "api_error"),
        (RuntimeError("bug"), "unexpected"),
    ],
)
def test_exceptions_map_to_reasons(exc, reason):
    failure = classify_exception(exc, 1.5)
    assert failure.reason == reason
    assert not failure.worth_retrying  # none of these deserve a second request for the same prompt
    assert failure.latency_seconds == 1.5


def test_the_underlying_error_type_is_kept_for_the_log():
    """The SDK hides what went wrong behind one exception type. The class name of the cause is
    logged (and nothing else of it), so a DNS failure can be told from a dropped connection."""
    def raised(cls, cause):
        try:
            raise cls(request=REQUEST) from cause
        except Exception as exc:
            return classify_exception(exc, 1.0)

    assert "(ConnectError)" in raised(groq.APIConnectionError, httpx.ConnectError("secret detail")).message
    assert "(ReadTimeout)" in raised(groq.APITimeoutError, httpx.ReadTimeout("slow")).message
    assert "secret detail" not in raised(groq.APIConnectionError, httpx.ConnectError("secret detail")).message
    assert raised(groq.APIConnectionError, None).message == "could not reach api.groq.com"


def test_a_call_that_never_returns_is_abandoned_at_the_deadline(monkeypatch):  # P3-23
    """The SDK's timeout is per socket read, so a connection that keeps trickling bytes can keep
    one call alive far beyond LLM_TIMEOUT_SECONDS. The call is abandoned at the deadline."""
    monkeypatch.setattr(llm, "DEADLINE_GRACE_SECONDS", 0.1)
    release = threading.Event()
    stuck = lambda: release.wait(10)  # noqa: E731 - blocks until the test ends
    try:
        gr, client = ranker(stuck, stuck, settings=replace(KEYED, llm_timeout_seconds=0.2))
        started = time.perf_counter()
        with pytest.raises(LLMFailure) as info:
            gr.rank("s", "u")
        elapsed = time.perf_counter() - started
        assert info.value.reason == "timeout" and "overall deadline" in info.value.message
        assert len(client.calls) == 2  # retried once, like any timeout
        assert elapsed < 2.0  # two deadlines of 0.3 s, not the 10 s the calls would have taken
    finally:
        release.set()


def test_the_deadline_does_not_cut_a_normal_call(monkeypatch):
    monkeypatch.setattr(llm, "DEADLINE_GRACE_SECONDS", 0.1)
    gr, client = ranker(lambda: completion(answer(("r_1", 1))), settings=replace(KEYED, llm_timeout_seconds=0.5))
    assert gr.rank("s", "u").result.picks[0].restaurant_id == "r_1" and len(client.calls) == 1


def test_a_stuck_call_can_still_be_followed_by_a_good_one(monkeypatch):
    monkeypatch.setattr(llm, "DEADLINE_GRACE_SECONDS", 0.1)
    release = threading.Event()
    try:
        gr, client = ranker(lambda: release.wait(10), completion(answer(("r_1", 1))), settings=replace(KEYED, llm_timeout_seconds=0.2))
        assert gr.rank("s", "u").result.picks and len(client.calls) == 2
    finally:
        release.set()


def test_timeout_is_retried_once_then_succeeds():  # P3-23
    sleeps = []
    gr, client = ranker(groq.APITimeoutError(request=REQUEST), completion(answer(("r_1", 1))), sleeps=sleeps)
    assert gr.rank("s", "u").result.picks
    assert len(client.calls) == 2 and len(sleeps) == 1


def test_timeout_after_the_retry_limit_fails():  # P3-23
    gr, client = ranker(groq.APITimeoutError(request=REQUEST), groq.APITimeoutError(request=REQUEST))
    with pytest.raises(LLMFailure) as info:
        gr.rank("s", "u")
    assert info.value.reason == "timeout" and len(client.calls) == 2  # LLM_MAX_RETRIES = 1


def test_server_error_and_dropped_connection_are_retried():  # P3-24, P3-26
    for first in (http_error(groq.InternalServerError, 502), groq.APIConnectionError(request=REQUEST)):
        gr, client = ranker(first, completion(answer(("r_1", 1))))
        gr.rank("s", "u")
        assert len(client.calls) == 2


def test_transport_retries_can_be_turned_off_per_call():
    gr, client = ranker(groq.APITimeoutError(request=REQUEST))
    with pytest.raises(LLMFailure):
        gr.rank("s", "u", transport_retries=0)
    assert len(client.calls) == 1


def test_retry_limit_comes_from_settings():
    gr, client = ranker(*[groq.APITimeoutError(request=REQUEST)] * 4, settings=replace(KEYED, llm_max_retries=3))
    with pytest.raises(LLMFailure):
        gr.rank("s", "u")
    assert len(client.calls) == 4


@pytest.mark.parametrize(
    "exc",
    [
        http_error(groq.RateLimitError, 429),  # fall back straight away, never wait for retry-after
        http_error(groq.AuthenticationError, 401),
        http_error(groq.BadRequestError, 400),
        http_error(groq.APIStatusError, 413),
    ],
)
def test_these_errors_are_never_retried(exc):  # P3-24, P3-25
    gr, client = ranker(exc, completion(answer(("r_1", 1))))
    with pytest.raises(LLMFailure):
        gr.rank("s", "u")
    assert len(client.calls) == 1


# --- Validate and merge (P3-07 to P3-18) ------------------------------------------------


def cands(rows) -> list[Candidate]:
    ds = dataset(rows)
    return [
        Candidate(restaurant=filtering.restaurant_from_row(ds.frame.iloc[i]), score=1.0, matched_extras=[], caveats=[])
        for i in range(len(ds.frame))
    ]


def merge(picks, candidates, *, requested=5, summary="Nice choices.", **kw):
    ds = dataset(many(1))  # only for the location and cuisine helpers
    result = RecommendationResult(
        summary=summary,
        picks=[
            RankedPick(restaurant_id=i, rank=r, explanation=e, matched_preferences=m)
            for i, r, e, m in [(p + ("Good.", []))[:4] if len(p) == 2 else p for p in picks]
        ],
    )
    return validate_and_merge(
        result,
        candidates,
        requested=requested,
        prefs=prefs(),
        location=filtering.resolve_location("Anywhere in Bangalore", ds),
        cuisine=filtering.resolve_cuisines([], ds),
        **kw,
    )


@pytest.fixture
def six():
    return cands([rest(f"Place {i}", rating=4.5 - i * 0.1, votes=500) for i in range(6)])


def ids(outcome) -> list[str]:
    return [p.restaurant.id for p in outcome.picks]


def test_valid_answer_is_merged_with_dataset_facts(six):
    outcome = merge([("r_0000", 1, "Great fit.", ["budget"]), ("r_0001", 2, "Also good.", [])], six, requested=2)
    assert outcome.ok and outcome.dropped == 0 and not outcome.summary_replaced
    first = outcome.picks[0]
    assert first.restaurant.name == "Place 0" and first.restaurant.rating == 4.5  # facts from the data
    assert first.explanation == "Great fit." and first.matched_preferences == ["budget"]
    assert outcome.summary == "Nice choices."


def test_unknown_ids_are_dropped_without_fuzzy_matching(six):  # P3-07
    outcome = merge([("r_0000", 1), ("R_0001", 2), ("r_9999", 3), ("r_0002 ", 4), ("r_0003", 5)], six, requested=3)
    assert ids(outcome) == ["r_0000", "r_0003"]
    assert outcome.unknown_ids == 3 and outcome.dropped == 3


def test_duplicate_ids_keep_the_first(six):  # P3-08
    outcome = merge([("r_0000", 1, "First.", []), ("r_0000", 2, "Second.", []), ("r_0001", 3)], six, requested=3)
    assert ids(outcome) == ["r_0000", "r_0001"]
    assert outcome.picks[0].explanation == "First." and outcome.duplicate_ids == 1


def test_more_picks_than_asked_keeps_the_first_n_by_rank(six):  # P3-09
    outcome = merge([(f"r_000{i}", i + 1) for i in range(6)], six, requested=3)
    assert ids(outcome) == ["r_0000", "r_0001", "r_0002"]
    assert outcome.dropped == 3 and outcome.summary_replaced  # the AI summary may name a hidden pick


def test_empty_picks_is_not_ok(six):  # P3-10
    outcome = merge([], six)
    assert not outcome.ok and outcome.picks == []


@pytest.mark.parametrize(
    "ranks",
    [
        [3, 1, 2],  # out of order
        [2, 2, 2],  # repeated: answer order breaks the tie
        [0, 1, 2],  # starting at 0
        [5, 9, 12],  # gaps
        [-1, 0, 1],
    ],
)
def test_ranks_are_sorted_then_renumbered(six, ranks):  # P3-11
    picks = [(f"r_000{i}", rank) for i, rank in enumerate(ranks)]
    outcome = merge(picks, six, requested=3)
    expected = [i for _, i in sorted(zip(ranks, ["r_0000", "r_0001", "r_0002"]), key=lambda t: t[0])]
    assert ids(outcome) == expected
    assert [p.rank for p in outcome.picks] == [1, 2, 3]


@pytest.mark.parametrize(
    "requested, valid, ok",
    [(5, 2, False), (5, 3, True), (4, 2, True), (4, 1, False), (3, 1, False), (3, 2, True), (1, 1, True), (1, 0, False), (2, 1, True)],
)
def test_fewer_than_half_surviving_is_not_ok(six, requested, valid, ok):  # P3-12
    picks = [(f"r_000{i}", i + 1) for i in range(valid)] + [("r_bad", 9)] * (requested - valid)
    assert merge(picks, six, requested=requested).ok is ok


def test_summary_replaced_when_a_pick_is_dropped(six):  # P3-13
    outcome = merge([("r_0000", 1), ("r_0001", 2), ("r_gone", 3)], six, requested=3, summary="Ghost Cafe is the best.")
    assert outcome.summary_replaced and "Ghost Cafe" not in outcome.summary
    assert "Place 0" in outcome.summary and "ranked by rating" not in outcome.summary  # not the rule-based wording


def test_ai_summary_kept_when_nothing_dropped(six):
    outcome = merge([("r_0000", 1), ("r_0001", 2)], six, requested=2, summary="Place 0 leads.")
    assert not outcome.summary_replaced and outcome.summary == "Place 0 leads."


def test_empty_summary_gets_the_template(six):
    outcome = merge([("r_0000", 1), ("r_0001", 2)], six, requested=2, summary="  ")
    assert outcome.summary_replaced and outcome.summary.startswith("2 picks for food anywhere in Bangalore")


def test_empty_explanation_uses_the_template(six):  # P3-14
    outcome = merge([("r_0000", 1, "  ", []), ("r_0001", 2, "Fine.", [])], six, requested=2)
    assert outcome.picks[0].explanation == "Rated 4.5 from 500 votes; serves North Indian; ₹500 for two."
    assert outcome.picks[1].explanation == "Fine." and outcome.template_explanations == 1


def test_long_explanation_is_cut_at_a_sentence(six):  # P3-15
    text = "This place is a solid choice for the budget. " * 30
    outcome = merge([("r_0000", 1, text, [])], six, requested=1)
    shown = outcome.picks[0].explanation
    assert len(shown) <= MAX_EXPLANATION_CHARS and shown.endswith(".") and "…" not in shown


def test_truncation_helpers():  # P3-15
    assert truncate_at_sentence("Short.", 600) == "Short."
    assert truncate_at_sentence("One. Two. Three.", 10) == "One. Two."  # whole sentences that fit
    cut = truncate_at_sentence("word " * 200, 50)
    assert len(cut) <= 50 and cut.endswith("…") and not cut.endswith(" …")
    assert truncate_at_sentence("A long first sentence runs on. Second.", 36) == "A long first sentence runs on."


def test_restaurant_ids_in_text_are_replaced_by_names():
    assert tidy_text("Pick r_8f3a2c91d0 over  r_0000000000.", {"r_8f3a2c91d0": "Jalsa"}) == "Pick Jalsa over ."


def test_relaxation_caveats_come_from_the_data_not_the_model(six):  # P3-18
    six[0].caveats = ["Rated 3.8, below your 4.0 minimum"]
    outcome = merge([("r_0000", 1, "Great, and no caveats at all.", [])], six, requested=1)
    assert outcome.picks[0].caveats == ["Rated 3.8, below your 4.0 minimum"]


def test_only_one_branch_per_chain_unless_not_enough_others():
    rows = [rest("Domino's Pizza", address=f"{i} Road", rating=4.5) for i in range(2)] + many(3, rating=4.0)
    chain = cands(rows)
    picks = [("r_0000", 1), ("r_0001", 2), ("r_0002", 3), ("r_0003", 4)]
    outcome = merge(picks, chain, requested=3)
    assert ids(outcome) == ["r_0000", "r_0002", "r_0003"] and outcome.dropped == 1 and outcome.summary_replaced
    # Only two restaurants, both branches of one chain: both are kept.
    outcome = merge([("r_0000", 1), ("r_0001", 2)], chain[:2], requested=2)
    assert ids(outcome) == ["r_0000", "r_0001"] and outcome.dropped == 0


def test_matched_preferences_are_cleaned(six):
    messy = ["  medium   budget ", "Medium Budget", "", "x" * 200] + [f"p{i}" for i in range(20)]
    shown = merge([("r_0000", 1, "Ok.", messy)], six, requested=1).picks[0].matched_preferences
    assert shown[0] == "medium budget" and len(shown) == 8 and all(len(s) <= 60 for s in shown)


# --- Numbers in explanations (P3-16) ----------------------------------------------------


@pytest.fixture
def rec():
    return cands([rest("Jalsa", rating=4.1, votes=775, cost=800)])[0].restaurant


def test_matching_numbers_are_fine(rec):
    text = "Rated 4.1 from 775 votes at ₹800 for two, within your ₹700 budget and above your 4.0 minimum."
    assert find_number_mismatches(text, rec, {4.0}, {700}) == []


def test_contradicting_numbers_are_found(rec):
    text = "Rated 4.5 from 1,200 votes at ₹500 for two."
    problems = find_number_mismatches(text, rec, set(), set())
    assert problems == ["rating 4.5 (record: 4.1)", "₹500 (record: 800)", "1200 votes (record: 775)"]


def test_the_budget_band_figures_are_not_wrong_prices(rec):
    # The model may quote the band as written in the prompt: "₹301–700" for medium (found in the Phase 5 run).
    text = "Fits the medium budget (₹301–700), at ₹800 for two."
    assert find_number_mismatches(text, rec, set(), budget_amounts(300, 700)) == []
    assert budget_amounts(300, 700) == {300, 301, 700}
    assert find_number_mismatches("Priced at ₹302.", rec, set(), budget_amounts(300, 700)) == ["₹302 (record: 800)"]


def test_other_money_formats(rec):
    assert find_number_mismatches("Costs Rs. 1,500 or INR 900.", rec, set(), set()) == [
        "₹1500 (record: 800)", "₹900 (record: 800)"
    ]


def test_mismatches_are_reported_but_the_text_and_facts_are_unchanged(six):
    outcome = merge([("r_0000", 1, "Rated 4.9 and cheap at ₹100.", [])], six, requested=1)
    assert outcome.picks[0].explanation == "Rated 4.9 and cheap at ₹100."  # not edited
    assert outcome.picks[0].restaurant.rating == 4.5 and outcome.picks[0].restaurant.cost_for_two == 500
    assert outcome.number_mismatches == ["r_0000: rating 4.9 (record: 4.5)", "r_0000: ₹100 (record: 500)"]


def test_unrated_restaurant_rating_in_text_is_a_mismatch():
    new = cands([rest("New", rating=None)])[0].restaurant
    assert find_number_mismatches("A great 4.5 rated spot", new, set(), set()) == ["rating 4.5 (record: None)"]


# --- Vote counts in prose (found in the Phase 5 run) ---------------------------------------------------


def test_a_rating_written_as_ratings_is_not_a_vote_count(rec):
    # "4.2 ratings" once read as "2 votes" and flagged every summary that said "solid 4.1 ratings"
    assert find_number_mismatches("Both offer solid 4.1 ratings.", rec, set(), set()) == []
    assert find_number_mismatches("4.1 reviews are in", rec, set(), set()) == []


@pytest.mark.parametrize("text, bad", [
    ("775 votes", False), ("over 700 votes", False), ("more than 775 votes", False), ("over 800 votes", True),
    ("nearly 800 votes", False), ("under 700 votes", True), ("about 750 votes", False), ("roughly 500 votes", True),
    ("1,200 votes", True), ("at least 775 reviews", False),
])
def test_vote_counts_with_a_qualifier(rec, text, bad):  # rec has 775 votes
    assert bool(find_number_mismatches(text, rec, set(), set())) is bad


# --- Text about another restaurant ---------------------------------------------------------------------------


@pytest.fixture
def named():
    return cands([rest("Alpha Kitchen"), rest("Beta Bistro"), rest("Gamma Grill"), rest("Zaika"), rest("Meghana Foods"), rest("Meghana Foods Grand")])


def test_an_explanation_about_another_candidate_is_replaced(named):
    outcome = merge([("r_0000", 1, "Beta Bistro serves North Indian food at a fair price.", ["budget"])], named, requested=1)
    assert outcome.wrong_subject == 1 and outcome.template_explanations == 1
    assert "Beta Bistro" not in outcome.picks[0].explanation and outcome.picks[0].restaurant.name == "Alpha Kitchen"


def test_an_explanation_that_names_its_own_restaurant_may_compare(named):
    outcome = merge([("r_0000", 1, "Alpha Kitchen is a better value than Beta Bistro.", [])], named, requested=1)
    assert outcome.wrong_subject == 0 and outcome.picks[0].explanation.startswith("Alpha Kitchen is")


def test_an_explanation_with_no_name_is_fine(named):
    outcome = merge([("r_0000", 1, "Serves North Indian food at a fair price.", [])], named, requested=1)
    assert outcome.wrong_subject == 0 and outcome.template_explanations == 0


def test_a_one_word_name_counts_only_at_the_start_of_a_sentence(named):
    assert names_another("Zaika serves kebabs.", "Alpha Kitchen", name_index(named)) == ["Zaika"]
    assert names_another("Serves zaika style kebabs.", "Alpha Kitchen", name_index(named)) == []


def test_a_short_form_of_its_own_name_is_not_another_restaurant(named):
    index = name_index(named)
    assert names_another("Meghana Foods Grand is family-friendly.", "Meghana Foods Grand", index) == []
    assert names_another("Meghana Foods is family-friendly.", "Meghana Foods Grand", index) == []  # a part of its own name
    # The other way round cannot be told apart from the pick's own name, so it is not flagged (no false alarms).
    assert names_another("Meghana Foods Grand is family-friendly.", "Meghana Foods", index) == []


def test_punctuation_and_case_do_not_hide_a_name():
    index = name_index(cands([rest("Dock Frost'd"), rest("9D Foods")]))
    assert names_found("9d foods, rated 4.1", index) == ["9D Foods"]
    assert names_found("DOCK FROST\u2019D leads", index) == ["Dock Frost'd"]


def test_a_summary_that_names_a_hidden_candidate_is_replaced(named):
    outcome = merge([("r_0000", 1, "Good.", []), ("r_0001", 2, "Good.", [])], named, requested=2,
                    summary="Alpha Kitchen and Beta Bistro lead, and Gamma Grill is also worth a look.")
    assert outcome.summary_named_hidden and outcome.summary_replaced and "Gamma Grill" not in outcome.summary
    outcome = merge([("r_0000", 1, "Good.", []), ("r_0001", 2, "Good.", [])], named, requested=2,
                    summary="Alpha Kitchen leads, followed by Beta Bistro.")
    assert not outcome.summary_named_hidden and not outcome.summary_replaced and outcome.summary.startswith("Alpha Kitchen leads")
    assert names_hidden("Alpha Kitchen and Gamma Grill", ["Alpha Kitchen"], name_index(named)) == ["Gamma Grill"]


def test_a_413_for_the_minutes_tokens_is_a_rate_limit_not_a_too_large_prompt():  # found in the Phase 5 run
    tpm = "Request too large for model `x` on tokens per minute (TPM): Limit 8000, Requested 8881, please reduce your message size"
    assert classify_exception(http_error(groq.APIStatusError, 413, tpm), 1.0).reason == "rate_limit"
    assert classify_exception(http_error(groq.APIStatusError, 413, "the prompt is too long"), 1.0).reason == "request_too_large"
