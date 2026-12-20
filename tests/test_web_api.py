"""The web API (docs/deployment-plan.md, V2 and V5), end to end over the ASGI app, with no network."""

from __future__ import annotations

import asyncio
from dataclasses import replace

import httpx
import pytest
from helpers import SETTINGS, FakeRanker, dataset, many, reply, rest

from recommender import web
from recommender.cache import ResultCache
from recommender.data import DataUnavailableError
from recommender.limits import MemoryLimiter
from recommender.llm import LLMFailure
from recommender.web import create_app

KEYED = replace(SETTINGS, groq_api_key="gsk_unit_test_key")
IDS = [f"r_{i:04d}" for i in range(8)]
ROWS = [rest(f"Place {i}", rating=4.6 - i * 0.1, votes=500) for i in range(8)]
BODY = {"location": "Indiranagar", "budget": "medium", "min_rating": 0.0}


def make(settings=KEYED, rows=ROWS, **kw):
    data = dataset(rows)
    kw.setdefault("cache", ResultCache())  # a fresh cache per app, so one test never feeds another
    return create_app(lambda: (settings, data), **kw)


def call(app, method, path, **kw):
    """One request through the ASGI app (the suite blocks httpx.Client, so this uses the async client)."""

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.request(method, path, **kw)

    return asyncio.run(run())


def ai_ranker():
    return FakeRanker(*[reply(IDS[:5], summary="Good places.", explanation="{id} is a good fit.") for _ in range(6)])


# --- health and options --------------------------------------------------------------------


def test_health_reports_the_data_and_whether_ai_is_set_up():
    r = call(make(), "GET", "/api/health")
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    body = r.json()
    assert body["status"] == "ok" and body["ai_configured"] is True and body["ai_enabled"] is True and body["dataset_version"]
    assert call(make(settings=SETTINGS), "GET", "/api/health").json()["ai_configured"] is False


def test_a_missing_dataset_is_a_plain_503_and_recovers_when_fixed():
    state = {"ready": False}
    data = dataset(ROWS)

    def services():
        if not state["ready"]:
            raise DataUnavailableError("the file /secret/path/restaurants.parquet is missing")
        return KEYED, data

    app = create_app(services)
    r = call(app, "GET", "/api/health")
    assert r.status_code == 503 and r.json() == {"error": "The service is not ready. Please try again later."}
    assert "secret" not in r.text
    state["ready"] = True
    assert call(app, "GET", "/api/health").status_code == 200  # a failure is not remembered


def test_options_come_from_the_data_and_settings():
    body = call(make(), "GET", "/api/options").json()
    assert body["locations"][0] == "Anywhere in Bangalore" and "Indiranagar" in body["locations"]
    assert [b["value"] for b in body["budgets"]] == ["low", "medium", "high"]
    assert "₹" in body["budgets"][1]["label"]
    assert {e["value"] for e in body["extras"]} == {"family_friendly", "quick_service", "delivery", "table_booking"}
    assert "North Indian" in body["cuisines"] and body["free_text_max"] == 500
    assert body["defaults"] == {"location": "Anywhere in Bangalore", "budget": "medium", "min_rating": 3.5}


# --- recommend ------------------------------------------------------------------------------


def test_an_ai_search_returns_what_the_page_shows_and_nothing_internal():
    ranker = ai_ranker()
    r = call(make(ranker=ranker), "POST", "/api/recommend", json=BODY)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-store"
    view = r.json()
    assert view["status"] == "ok" and view["source"] == "ai" and view["source_label"] == "AI-ranked"
    assert view["summary"] == "Good places." and view["notice"] is None and len(view["picks"]) == 5
    first = view["picks"][0]
    assert first["rank"] == 1 and first["name"] == "Place 0" and first["place"] == "Indiranagar"
    assert first["rating"].startswith("4.6 out of 5") and "for two" in first["cost"]
    assert first["explanation"] == "r_0000 is a good fit." and first["matches"] == ["medium budget"] and first["guesses"] == []
    assert view["heading"].startswith("Showing 5 restaurants for Indiranagar")
    assert len(ranker.calls) == 1
    assert not {"usage", "prompt", "restaurant_id", "id"} & set(first) and "r_0000" not in str(view["heading"])


def test_a_failed_ai_call_is_a_rating_ranked_answer_with_the_usual_notice():
    ranker = FakeRanker(LLMFailure("rate_limit", "TPD"))
    view = call(make(ranker=ranker), "POST", "/api/recommend", json=BODY).json()
    assert view["status"] == "ok" and view["source"] == "fallback" and view["source_label"] == "Ranked by rating"
    assert view["notice"]["headline"].startswith("AI explanations are unavailable") and view["summary"] == ""
    assert "busy" in view["notice"]["detail"] and len(view["picks"]) == 5


def test_no_key_means_a_rating_ranked_answer():
    view = call(make(settings=SETTINGS), "POST", "/api/recommend", json=BODY).json()
    assert view["source"] == "fallback" and "not set up" in view["notice"]["detail"]


def test_a_search_with_no_match_gives_a_message_and_suggestions():
    view = call(make(), "POST", "/api/recommend", json={**BODY, "location": "Indiranagr"}).json()
    assert view["status"] == "unknown_location" and "Indiranagar" in view["message"]
    assert "picks" not in view
    city = call(make(), "POST", "/api/recommend", json={**BODY, "location": "Mumbai"}).json()
    assert city["status"] == "city_not_covered" and city["title"] == "Only Bangalore is covered"
    assert city["suggestions"] == [{"text": "Search anywhere in Bangalore", "action": "anywhere"}]


def test_text_from_the_data_is_passed_through_as_plain_text():
    rows = [rest("<script>alert(1)</script> Cafe", rating=4.6, votes=500, cuisines=["North Indian"])] + ROWS[1:]
    view = call(make(rows=rows, ranker=FakeRanker(LLMFailure("timeout", "slow"))), "POST", "/api/recommend", json=BODY).json()
    assert any(p["name"].startswith("<script>") for p in view["picks"])  # the page uses textContent, never HTML


# --- bad requests ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [{**BODY, "budget": "cheap"}, {**BODY, "min_rating": 9}, {**BODY, "extras": ["jacuzzi"]}, {**BODY, "surprise": 1}, {}],
)
def test_invalid_choices_get_a_422_that_names_the_problem(body):
    r = call(make(), "POST", "/api/recommend", json=body)
    assert r.status_code == 422
    assert r.json()["error"] == "Please check your choices." and r.json()["problems"]
    assert "cheap" not in r.text and "jacuzzi" not in r.text  # the input is never echoed back


def test_a_body_that_is_not_json_is_a_422():
    assert call(make(), "POST", "/api/recommend", content=b"not json").status_code == 422


def test_an_oversized_body_is_a_413_before_anything_runs():
    ranker = ai_ranker()
    r = call(make(ranker=ranker), "POST", "/api/recommend", content=b"x" * (web.MAX_BODY_BYTES + 1))
    assert r.status_code == 413 and ranker.calls == []


def test_an_unexpected_error_is_a_generic_500(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret detail gsk_abcdefghijklmnopqrstuvwxyz")

    monkeypatch.setattr(web, "recommend", boom)
    r = call(make(), "POST", "/api/recommend", json=BODY)
    assert r.status_code == 500 and r.json() == {"error": "Something went wrong while finding restaurants. Please try again."}
    assert "secret" not in r.text and "gsk_" not in r.text


def test_the_api_docs_pages_are_not_served():
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert call(make(), "GET", path).status_code == 404


# --- the AI allowance (V5) ---------------------------------------------------------------------


def test_a_visitor_over_the_allowance_still_gets_an_answer_without_ai():
    ranker = ai_ranker()
    app = make(ranker=ranker, limiter=MemoryLimiter(1))
    first = call(app, "POST", "/api/recommend", json=BODY, headers={"x-forwarded-for": "203.0.113.5"}).json()
    second = call(app, "POST", "/api/recommend", json={**BODY, "min_rating": 0.1}, headers={"x-forwarded-for": "203.0.113.5"}).json()
    assert first["source"] == "ai"
    assert second["source"] == "fallback" and second["status"] == "ok" and len(second["picks"]) == 5
    assert second["notice"]["headline"] == "You have used your AI searches for this hour."
    assert len(ranker.calls) == 1  # the second search spent no tokens
    other = call(app, "POST", "/api/recommend", json={**BODY, "min_rating": 0.2}, headers={"x-forwarded-for": "198.51.100.7"}).json()
    assert other["source"] == "ai"  # another visitor has their own allowance


def test_the_ai_can_be_switched_off_for_the_whole_site():
    ranker = ai_ranker()
    off = replace(KEYED, web_ai_enabled=False)
    view = call(make(settings=off, ranker=ranker), "POST", "/api/recommend", json=BODY).json()
    assert view["source"] == "fallback" and view["notice"]["headline"] == "AI explanations are switched off."
    assert ranker.calls == [] and call(make(settings=off), "GET", "/api/health").json()["ai_enabled"] is False


def test_a_zero_allowance_means_no_ai_for_anyone():
    ranker = ai_ranker()
    view = call(make(settings=replace(KEYED, web_ai_per_hour=0), ranker=ranker), "POST", "/api/recommend", json=BODY).json()
    assert view["source"] == "fallback" and ranker.calls == []


def test_many_picks_are_not_padded():
    view = call(make(rows=many(3, "Few")), "POST", "/api/recommend", json=BODY).json()
    assert len(view["picks"]) == 3 and view["few_results_note"] == "Only 3 restaurants matched."
