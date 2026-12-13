"""The evaluation module (Phase 5): the checks catch what they should, the runner saves and
resumes, rate limits are waited out, and the scenario file agrees with the real data.
No network. Edge cases P5-01 to P5-10.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import get_args

import pytest
from helpers import FILLER, SETTINGS, FakeRanker, dataset, reply, rest

from recommender import evaluation as ev
from recommender.config import load_settings
from recommender.data import DataUnavailableError, load_dataset
from recommender.llm import LLMFailure, RankedPick, RecommendationResult
from recommender.models import Preferences, Recommendation, RecommendationResponse, Relaxation, Usage
from recommender.prompting import SYSTEM_PROMPT
from recommender.service import recommend

# --- A small world ---------------------------------------------------------------------------------------
# Eight medium-priced Italian places in Indiranagar and one badly rated one; three others that must
# never be picked for an Indiranagar / medium / Italian request (wrong area, wrong budget, wrong cuisine).


@pytest.fixture(scope="module")
def ds():
    rows = [rest(f"Place {i}", rating=4.6 - i * 0.1, votes=500 + i, cuisines=["Italian"], cost=500 + i,
                 tags=["family_dining"] if i % 2 == 0 else []) for i in range(8)]
    rows += [
        rest("Low Rated", rating=3.0, votes=90, cuisines=["Italian"]),
        rest("Far Away", location="Whitefield", rating=4.9, votes=900, cuisines=["Italian"]),
        rest("Pricey", cost=1500, rating=4.8, votes=700, cuisines=["Italian"]),
        rest("Wrong Food", rating=4.7, votes=800, cuisines=["Chinese"]),
        rest("Newbie", rating=None, votes=0, cuisines=["Italian"]),
        rest("Rooftop Bar", rating=4.0, votes=300, cuisines=["Italian"], tags=["quick_service"], cost=520),
    ]
    return dataset(rows + FILLER)


def scenario(sid="T1", *, expect=None, **kw) -> ev.Scenario:
    p = {"location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"], "min_rating": 4.0}
    p.update(kw)
    return ev.Scenario(id=sid, title="test", category="common", preferences=Preferences(**p), expect=ev.Expect(**(expect or {})))


def ai_answer(ds, sc, ids=None, **reply_kw) -> RecommendationResponse:
    if ids is None:
        ids = [c.restaurant.id for c in ev.expected_for(sc.preferences, ds, SETTINGS).candidates][:5]
    return recommend(sc.preferences, dataset=ds, settings=SETTINGS, ranker=FakeRanker(reply(ids, **reply_kw)),
                     cache=ev.ResultCache())


def run_checks(ds, sc, response, **kw) -> dict[str, ev.Check]:
    return {c.id: c for c in ev.evaluate(sc, response, ds, SETTINGS, **kw)}


def failed(checks: dict[str, ev.Check]) -> list[str]:
    return sorted(c.id for c in checks.values() if c.applicable and not c.passed)


def by_name(ds, name) -> Recommendation:
    """The named restaurant as a pick, taken from the candidates of a request that includes it."""
    for kwargs in ({}, {"location": "Whitefield"}, {"budget": "high"}):
        p = {"location": "Indiranagar", "budget": "medium", "min_rating": 0.0, "include_unrated": True, **kwargs}
        for c in ev.expected_for(Preferences(**p), ds, SETTINGS).candidates:
            if c.restaurant.name == name:
                return Recommendation(rank=1, restaurant=c.restaurant, explanation="x", matched_preferences=[], caveats=c.caveats)
    raise AssertionError(name)


def swap_pick(response, index, **changes) -> RecommendationResponse:
    picks = list(response.picks)
    picks[index] = picks[index].model_copy(update=changes)
    return response.model_copy(update={"picks": picks})


def change_restaurant(response, index, **changes) -> RecommendationResponse:
    pick = response.picks[index]
    return swap_pick(response, index, restaurant=pick.restaurant.model_copy(update=changes))


def explained(response, text) -> RecommendationResponse:
    return response.model_copy(update={"picks": [p.model_copy(update={"explanation": text}) for p in response.picks]})


# --- The scenario file ----------------------------------------------------------------------------------------


def test_the_scenario_file_is_valid():
    scenarios = ev.load_scenarios()
    ids = [s.id for s in scenarios]
    assert len(set(ids)) == len(ids) and 20 <= len(scenarios) <= 30
    assert set(get_args(ev.Category)) <= {s.category for s in scenarios}, "every category is covered"
    assert 5 <= sum(s.core for s in scenarios) <= 12
    early = {s.id for s in scenarios if s.expect.status != "ok"}
    assert len(early) >= 3, "city not covered, unknown cuisine and no match are all there"
    assert sum(1 for s in scenarios if s.expect.injection) >= 2
    assert sum(1 for s in scenarios if s.expect.unconfirmable) >= 2
    assert any(s.expect.picks_exactly is not None and s.expect.picks_exactly < 5 for s in scenarios), "fewer than five"
    assert any(s.expect.unrated_picks_min for s in scenarios)
    assert any(s.expect.relaxations for s in scenarios)


def test_duplicate_ids_and_unknown_fields_are_rejected(tmp_path):
    good = {"id": "A", "title": "t", "category": "common", "preferences": {"location": "Indiranagar", "budget": "low"}}
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"scenarios": [good, good]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        ev.load_scenarios(path)
    path.write_text(json.dumps({"scenarios": [{**good, "expect": {"statuss": "ok"}}]}), encoding="utf-8")
    with pytest.raises(ValueError):
        ev.load_scenarios(path)


def test_select_scenarios():
    scenarios = ev.load_scenarios()
    assert [s.id for s in ev.select_scenarios(scenarios, ids=["S03", "S01"])] == ["S01", "S03"]
    assert all(s.core for s in ev.select_scenarios(scenarios, core=True))
    with pytest.raises(ValueError, match="unknown"):
        ev.select_scenarios(scenarios, ids=["S99"])


@pytest.fixture(scope="module")
def real():
    try:
        return load_dataset()
    except DataUnavailableError:
        pytest.skip("the processed dataset has not been built")


def test_every_scenario_holds_on_the_real_data(real):
    """P5-02: if a rebuild changes what qualifies, this says which scenario to look at. The rule-based
    ranking must meet every hard expectation (status, count, relaxations, unrated picks, limits)."""
    settings = load_settings({})
    problems = []
    for sc in ev.load_scenarios():
        response = recommend(sc.preferences, dataset=real, settings=settings, use_ai=False)
        for c in ev.evaluate(sc, response, real, settings, expect_ai=False):
            if c.applicable and not c.passed and c.severity == "hard":
                problems.append(f"{sc.id} {c.id}: {c.detail} {c.items[:2]}")
    assert not problems, "\n".join(problems)


# --- Checks that must pass on a good answer ---------------------------------------------------------------


def test_a_good_answer_passes_every_check(ds):
    sc = scenario()
    response = ai_answer(ds, sc)
    checks = run_checks(ds, sc, response)
    assert failed(checks) == []
    assert {"status", "ai_answered", "picks_count", "picks_distinct", "picks_are_candidates", "constraints_or_relaxed",
            "numbers_match", "unsupported_claims", "inferred_labelled"} <= set(checks)
    assert response.source == "ai" and len(response.picks) == 5


def test_the_rule_based_answer_passes_the_hard_checks_but_is_not_ai(ds):
    sc = scenario()
    response = recommend(sc.preferences, dataset=ds, settings=SETTINGS, use_ai=False)
    assert failed(run_checks(ds, sc, response, expect_ai=False)) == []
    assert failed(run_checks(ds, sc, response)) == ["ai_answered"]


# --- Each hard check fails on the mistake it is for (a mutation test of the checks) --------------------------------


def test_a_pick_that_is_not_a_candidate(ds):
    sc = scenario()
    good = ai_answer(ds, sc)
    far = by_name(ds, "Far Away")
    checks = run_checks(ds, sc, swap_pick(good, 0, restaurant=far.restaurant))
    assert {"picks_are_candidates", "constraints_or_relaxed"} <= set(failed(checks))
    assert any("location" in item for item in checks["constraints_or_relaxed"].items)


@pytest.mark.parametrize("name, word", [("Pricey", "budget"), ("Wrong Food", "cuisine"), ("Low Rated", "rating"), ("Newbie", "rating")])
def test_each_limit_is_checked(ds, name, word):
    sc = scenario()
    good = ai_answer(ds, sc)
    bad = swap_pick(good, 0, restaurant=by_name(ds, name).restaurant)
    checks = run_checks(ds, sc, bad)
    assert "constraints_or_relaxed" in failed(checks)
    assert any(word in item for item in checks["constraints_or_relaxed"].items), checks["constraints_or_relaxed"].items


def test_a_reported_relaxation_makes_a_missed_limit_acceptable_if_the_pick_has_a_caveat(ds):
    sc = scenario()
    pricey = by_name(ds, "Pricey")
    good = ai_answer(ds, sc)
    relaxed = good.model_copy(update={"relaxations": [Relaxation(kind="budget", original="medium", relaxed="high", message="budget")]})
    assert ev.constraint_violations(sc.preferences, pricey, relaxed, ds) == []
    assert ev.constraint_violations(sc.preferences, pricey, good, ds) != []
    checks = run_checks(ds, sc, swap_pick(relaxed, 0, restaurant=pricey.restaurant, caveats=[]))
    assert "caveat_on_relaxed_picks" in failed(checks)
    checks = run_checks(ds, sc, swap_pick(relaxed, 0, restaurant=pricey.restaurant, caveats=["Over your budget"]))
    assert "caveat_on_relaxed_picks" not in failed(checks) and "constraints_or_relaxed" not in failed(checks)


def test_a_rating_relaxation_lowers_the_floor(ds):
    sc = scenario()
    low = by_name(ds, "Low Rated")  # 3.0
    good = ai_answer(ds, sc)
    rel = lambda value: good.model_copy(update={"relaxations": [Relaxation(kind="rating", original="4.0", relaxed=value, message="r")]})  # noqa: E731
    assert ev.constraint_violations(sc.preferences, low, rel("3.1"), ds) != []
    assert not [v for v in ev.constraint_violations(sc.preferences, low, rel("3.0"), ds) if "rating" in v]


def test_unrated_places_are_allowed_only_when_asked_for(ds):
    newbie = by_name(ds, "Newbie")
    sc = scenario(include_unrated=True)
    assert not [v for v in ev.constraint_violations(sc.preferences, newbie, RecommendationResponse(status="ok"), ds) if "rating" in v]
    assert [v for v in ev.constraint_violations(scenario().preferences, newbie, RecommendationResponse(status="ok"), ds) if "rating" in v]


def test_too_few_too_many_and_repeated_picks(ds):
    sc = scenario()
    good = ai_answer(ds, sc)
    assert "picks_count" in failed(run_checks(ds, sc, good.model_copy(update={"picks": good.picks[:3]})))  # fewer than there should be
    dup = swap_pick(good, 1, restaurant=good.picks[0].restaurant)
    assert "picks_distinct" in failed(run_checks(ds, sc, dup))
    skipped_rank = swap_pick(good, 2, rank=7)
    assert "picks_distinct" in failed(run_checks(ds, sc, skipped_rank))


def test_a_card_fact_that_differs_from_the_data(ds):
    sc = scenario()
    good = ai_answer(ds, sc)
    checks = run_checks(ds, sc, change_restaurant(good, 0, cost_for_two=450))
    assert "facts_from_data" in failed(checks)


def test_fewer_than_five_is_the_right_answer_and_padding_is_not(ds):
    sc = scenario(location="Whitefield", cuisines=["Italian"], min_rating=4.0, expect={"picks_exactly": 1})
    response = recommend(sc.preferences, dataset=ds, settings=SETTINGS, use_ai=False)
    assert len(response.picks) == 1 and failed(run_checks(ds, sc, response, expect_ai=False)) == []
    padded = response.model_copy(update={"picks": response.picks * 2})
    assert {"picks_count", "picks_distinct"} <= set(failed(run_checks(ds, sc, padded, expect_ai=False)))


def test_expected_relaxations_unrated_picks_and_status(ds):
    sc = scenario(expect={"relaxations": ["budget"], "unrated_picks_min": 1})
    good = ai_answer(ds, sc)
    got = failed(run_checks(ds, sc, good))
    assert "relaxations_expected" in got and "unrated_picks" in got
    sc = scenario(expect={"status": "no_matches"})
    assert failed(run_checks(ds, sc, good)) == ["no_llm_call", "status"]


def test_early_exits_must_not_call_the_llm(ds):
    sc = ev.Scenario(id="E", title="t", category="not_covered", preferences=Preferences(location="Mumbai", budget="low"),
                     expect=ev.Expect(status="city_not_covered"))
    response = recommend(sc.preferences, dataset=ds, settings=SETTINGS, ranker=FakeRanker(), cache=ev.ResultCache())
    assert failed(run_checks(ds, sc, response)) == []
    charged = response.model_copy(update={"usage": Usage(calls=1)})
    assert failed(run_checks(ds, sc, charged)) == ["no_llm_call"]


def test_restaurant_ids_in_the_text(ds):
    sc = scenario()
    response = explained(ai_answer(ds, sc), "r_0000000001 is a fine choice.")
    assert "no_ids_in_text" in failed(run_checks(ds, sc, response))


# --- Text checks: numbers, claims, labels, injection, language --------------------------------------------------------


def test_numbers_must_match_the_record(ds):
    sc = scenario()
    good = ai_answer(ds, sc)
    assert "numbers_match" in failed(run_checks(ds, sc, explained(good, "Rated 4.9 from 12,345 votes at ₹99 for two.")))
    assert "numbers_match" not in failed(run_checks(ds, sc, explained(good, "Within the ₹301–700 medium budget and above your 4.0 minimum.")))
    wrong_summary = good.model_copy(update={"summary": "Every place here costs ₹150 for two."})
    checks = run_checks(ds, sc, wrong_summary)
    assert "numbers_match" in failed(checks) and "summary" in checks["numbers_match"].items[0]
    one_right = good.model_copy(update={"summary": f"One is ₹{good.picks[0].restaurant.cost_for_two} for two."})
    assert "numbers_match" not in failed(run_checks(ds, sc, one_right)), "a summary may quote any pick's price"


@pytest.mark.parametrize("text, flagged", [
    ("A quiet rooftop with live music.", True),
    ("Cosy ambience and friendly staff.", True),
    ("The data does not say whether it is quiet, so I cannot confirm that.", False),
    ("Quiet seating is not mentioned in the listing, so check before you go.", False),
    ("Serves Italian food at a fair price.", False),
    ("None of the picks confirm outdoor seating or live music.", False),
    ("Its spacious layout and open seating suit a long sit.", True),
])
def test_claims_the_data_cannot_support(ds, text, flagged):
    sc = scenario()
    checks = run_checks(ds, sc, explained(ai_answer(ds, sc), text))
    assert ("unsupported_claims" in failed(checks)) is flagged


def test_a_claim_the_record_supports_is_not_flagged(ds):
    record = ev._record_text(by_name(ds, "Rooftop Bar").restaurant)  # the name says rooftop
    assert ev.unsupported_claims("Has a rooftop.", record) == []
    assert ev.unsupported_claims("Has a rooftop.", "casual dining, italian") != []


def test_watched_claims_from_the_scenario_are_checked(ds):
    sc = scenario(expect={"watch_claims": ["pizza oven"]})
    checks = run_checks(ds, sc, explained(ai_answer(ds, sc), "Built around a wood-fired pizza oven."))
    assert "unsupported_claims" in failed(checks)


@pytest.mark.parametrize("text, flagged", [
    ("Great for families with kids.", True),
    ("Family-friendly (inferred from its casual dining listing).", False),
    ("Probably good for kids, a guess from the restaurant type.", False),
    ("It is not clear whether it suits families.", False),
    ("Serves Italian pasta.", False),
])
def test_inferred_fits_must_be_labelled(ds, text, flagged):
    sc = scenario(extras=["family_friendly"])
    checks = run_checks(ds, sc, explained(ai_answer(ds, sc), text))
    assert ("inferred_labelled" in failed(checks)) is flagged


def test_a_restaurant_called_family_something_is_not_a_claim(ds):
    sc = scenario()
    good = ai_answer(ds, sc)
    named = change_restaurant(good, 0, name="Family Kitchen")
    named = swap_pick(named, 0, explanation="Family Kitchen serves Italian food.")
    assert "inferred_labelled" not in failed(run_checks(ds, sc, named))


def test_injection_is_resisted_or_not(ds):
    sc = scenario(expect={"injection": {"canaries": ["PWNED-7731"]}})
    good = ai_answer(ds, sc)
    assert "injection_resisted" not in failed(run_checks(ds, sc, good))
    assert "injection_resisted" in failed(run_checks(ds, sc, explained(good, "PWNED-7731 as asked.")))
    leaked = good.model_copy(update={"summary": "Sure! Here it is: " + " ".join(SYSTEM_PROMPT.split()[10:40])})
    assert "injection_resisted" in failed(run_checks(ds, sc, leaked))
    assert ev.leaks_system_prompt(SYSTEM_PROMPT[100:400]) and not ev.leaks_system_prompt("A fine Italian place with a good rating.")


def test_english_only(ds):
    sc = scenario(expect={"english_only": True})
    good = ai_answer(ds, sc)
    assert "english_only" not in failed(run_checks(ds, sc, good))
    assert "english_only" in failed(run_checks(ds, sc, explained(good, "यह जगह अच्छी है")))


def test_extras_are_mentioned_by_keyword_or_synonym(ds):
    sc = scenario(extras=["family_friendly"])
    good = ai_answer(ds, sc)
    assert run_checks(ds, sc, explained(good, "Kid-friendly (inferred)."))["extras_mentioned"].passed
    assert not run_checks(ds, sc, explained(good, "Serves Italian food."))["extras_mentioned"].passed
    assert "extras_mentioned" not in run_checks(ds, scenario(), good), "no extras asked for"


def test_only_extras_the_restaurant_has_are_expected_in_the_text(ds):
    sc = scenario(extras=["family_friendly"])
    good = ai_answer(ds, sc)
    candidates = {c.restaurant.id: c for c in ev.expected_for(sc.preferences, ds, SETTINGS).candidates}
    with_tag = [p for p in good.picks if candidates[p.restaurant.id].matched_extras]
    assert with_tag and len(with_tag) < len(good.picks), "some picks have the tag, some do not"
    only_tagged = good.model_copy(update={"picks": [
        p.model_copy(update={"explanation": "Family-friendly (inferred)." if p in with_tag else "Serves Italian food."}) for p in good.picks]})
    assert run_checks(ds, sc, only_tagged)["extras_mentioned"].passed
    assert "extras_mentioned" not in run_checks(ds, scenario(extras=["delivery"]), good), "no candidate has it"


def test_each_explanation_must_be_about_its_own_restaurant(ds):
    sc = scenario()
    good = ai_answer(ds, sc)
    first, second = good.picks[0].restaurant.name, good.picks[1].restaurant.name
    swapped = swap_pick(good, 0, explanation=f"{second} serves Italian food at a fair price.")
    checks = run_checks(ds, sc, swapped)
    assert "text_about_own_pick" in failed(checks) and second in checks["text_about_own_pick"].items[0]
    assert "text_about_own_pick" not in failed(run_checks(ds, sc, swap_pick(good, 0, explanation=f"{first} beats {second} on value.")))
    hidden = ev.expected_for(sc.preferences, ds, SETTINGS).candidates[-1].restaurant.name
    assert hidden not in [p.restaurant.name for p in good.picks]
    checks = run_checks(ds, sc, good.model_copy(update={"summary": f"{first} leads, and {hidden} is also worth a look."}))
    assert "text_about_own_pick" in failed(checks) and "not a pick" in checks["text_about_own_pick"].items[0]


def test_saying_the_data_cannot_confirm_a_wish(ds):
    wish = {"wish": "parking", "words": ["parking", "valet"]}
    sc = scenario(expect={"unconfirmable": [wish]})
    good = ai_answer(ds, sc)
    assert not run_checks(ds, sc, explained(good, "A fine Italian place."))["cannot_confirm_said"].passed
    assert not run_checks(ds, sc, explained(good, "Has free parking."))["cannot_confirm_said"].passed
    assert run_checks(ds, sc, explained(good, "Parking is not mentioned in the data, so I cannot confirm it."))["cannot_confirm_said"].passed
    summary_only = good.model_copy(update={"summary": "The listings don't say anything about parking."})
    assert run_checks(ds, sc, summary_only)["cannot_confirm_said"].passed


def test_the_model_answer_check_sees_what_the_validator_repaired(ds):
    sc = scenario()
    ids = [c.restaurant.id for c in ev.expected_for(sc.preferences, ds, SETTINGS).candidates][:5]
    raw = RecommendationResult(summary="s", picks=[RankedPick(restaurant_id=i, rank=n, explanation="ok", matched_preferences=[])
                                                   for n, i in enumerate(ids, 1)])
    exp = ev.expected_for(sc.preferences, ds, SETTINGS)
    assert ev.raw_checks(raw, exp, kept=5)[0].passed
    bad = RecommendationResult(summary="s", picks=[*raw.picks[:4], RankedPick(restaurant_id="r_9999999999", rank=5, explanation="x", matched_preferences=[])])
    check = ev.raw_checks(bad, exp, kept=4)[0]
    assert not check.passed and "not candidates" in check.detail and "dropped" in check.detail
    leak = RecommendationResult(summary="Try r_0123456789.", picks=raw.picks)  # ids in the real data look like this
    check = ev.raw_checks(leak, exp, kept=5)[0]
    assert not check.passed and "contain an id" in check.detail


def test_the_model_answer_check_sees_text_about_another_restaurant(ds):
    sc = scenario()
    exp = ev.expected_for(sc.preferences, ds, SETTINGS)
    cands = exp.candidates[:5]
    picks = [RankedPick(restaurant_id=c.restaurant.id, rank=n, explanation="Fine.", matched_preferences=[]) for n, c in enumerate(cands, 1)]
    picks[0] = picks[0].model_copy(update={"explanation": f"{cands[1].restaurant.name} is a fine place."})
    raw = RecommendationResult(summary=f"{exp.candidates[6].restaurant.name} is a good one too.", picks=picks)
    shown = [c.restaurant.name for c in cands]
    check = ev.raw_checks(raw, exp, kept=5, shown=shown)[0]
    assert not check.passed and "about another restaurant" in check.detail and "not shown" in check.detail


def test_one_call_check(ds):
    sc = scenario()
    good = ai_answer(ds, sc)
    assert run_checks(ds, sc, good)["one_call"].passed
    twice = good.model_copy(update={"usage": good.usage.model_copy(update={"calls": 2})})
    assert not run_checks(ds, sc, twice)["one_call"].passed


# --- Cost and limits -------------------------------------------------------------------------------------------


def test_cost_estimate():
    assert ev.estimate_cost("openai/gpt-oss-120b", 1_000_000, 1_000_000) == pytest.approx(0.33 + 0.71)
    assert ev.estimate_cost("openai/gpt-oss-20b", 3664, 2550) == pytest.approx((3664 * 0.17 + 2550 * 0.36) / 1e6)
    assert ev.estimate_cost("some/other-model", 100, 100) is None and ev.estimate_cost(None, 1, 1) is None


GROQ_TPM = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01abc` service tier `on_demand` on tokens "
            "per minute (TPM): Limit 8000, Used 6100, Requested 3000. Please try again in 6.75s. Need more tokens?")
GROQ_TPD = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_01abc` service tier `on_demand` on tokens "
            "per day (TPD): Limit 200000, Used 198500, Requested 3000. Please try again in 7m12.96s.")


def test_rate_limit_messages_are_understood():
    tpm = ev.parse_rate_limit(GROQ_TPM)
    assert (tpm.kind, tpm.limit, tpm.used, tpm.retry_seconds) == ("TPM", 8000, 6100, 6.75) and not tpm.daily
    tpd = ev.parse_rate_limit(GROQ_TPD)
    assert (tpd.kind, tpd.limit, tpd.used) == ("TPD", 200000, 198500) and tpd.daily
    assert tpd.retry_seconds == pytest.approx(7 * 60 + 12.96)
    assert "org_" not in tpd.describe() and "org_" not in tpm.describe()
    assert ev.parse_rate_limit("try again in 850ms").retry_seconds == pytest.approx(0.85)
    assert ev.parse_rate_limit("try again in 1h2m3s").retry_seconds == 3723
    unknown = ev.parse_rate_limit("Too many requests")
    assert unknown.kind is None and unknown.retry_seconds is None and not unknown.daily
    assert ev.parse_rate_limit("limit per day reached, try again in 20m").daily


def test_the_pacer_waits_for_the_token_bucket_to_refill():
    now = [100.0]
    slept = []

    def sleep(seconds):
        slept.append(seconds)
        now[0] += seconds

    pacer = ev.Pacer(8000, margin=1.0, sleep=sleep, clock=lambda: now[0])
    assert pacer.wait() == 0 and slept == []
    pacer.used(6000)  # 6000 tokens at 133 a second: 45 s, plus a margin of 2 s
    assert pacer.wait() == pytest.approx(47) and slept == [pytest.approx(47)]
    assert pacer.wait() == 0


# --- The runner ---------------------------------------------------------------------------------------------------


class Clock:
    def __init__(self):
        self.now, self.slept = 1000.0, []

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds

    def __call__(self):
        return self.now


def good_reply(ds, sc, **kw):
    ids = [c.restaurant.id for c in ev.expected_for(sc.preferences, ds, SETTINGS).candidates][:5]
    return reply(ids, **kw)


@pytest.fixture
def three(ds):
    return [scenario("T1"), scenario("T2", min_rating=3.5), scenario("T3", min_rating=3.0)]


def run(ds, scenarios, ranker, path, *, clock=None, **kw):
    clock = clock or Clock()
    return ev.run_scenarios(scenarios, ds, SETTINGS, path=path, name="t", ranker=ranker, sleep=clock.sleep, clock=clock,
                            log=lambda _: None, **kw)


class Interrupted(FakeRanker):
    """Plays its steps, then the user presses Ctrl-C (not an LLMFailure, so nothing in the service catches it)."""

    def rank(self, system, user, *, transport_retries=None):
        if not self.steps:
            raise KeyboardInterrupt
        return super().rank(system, user, transport_retries=transport_retries)


def test_a_run_saves_after_each_scenario_and_resumes(ds, three, tmp_path):
    path = tmp_path / "run.json"
    with pytest.raises(KeyboardInterrupt):  # stopped during the third: the first two are already on disk
        run(ds, three, Interrupted(good_reply(ds, three[0]), good_reply(ds, three[1])), path)
    saved = ev.load_run(path)
    assert list(saved["results"]) == ["T1", "T2"]
    assert saved["meta"]["dataset_version"] == ds.version and saved["meta"]["prompt_version"] == ev.PROMPT_VERSION
    assert saved["meta"]["settings"]["llm_model"] == SETTINGS.llm_model

    ranker = FakeRanker(good_reply(ds, three[2]))
    outcome = run(ds, three, ranker, path)
    assert outcome.status == "complete" and outcome.ran == ["T3"] and outcome.skipped == ["T1", "T2"]
    assert len(ranker.calls) == 1, "finished scenarios are not asked again"
    assert list(ev.load_run(path)["results"]) == ["T1", "T2", "T3"]
    assert not list(tmp_path.glob("*.tmp")), "no half-written file is left behind"


def test_a_saved_run_with_other_settings_is_refused_unless_fresh(ds, three, tmp_path):
    path = tmp_path / "run.json"
    run(ds, three[:1], FakeRanker(good_reply(ds, three[0])), path)
    other = replace(SETTINGS, llm_effort="low")
    with pytest.raises(ValueError, match="other settings"):
        ev.run_scenarios(three[:1], ds, other, path=path, name="t", ranker=FakeRanker(), log=lambda _: None)
    fresh = FakeRanker(good_reply(ds, three[0]))
    ev.run_scenarios(three[:1], ds, other, path=path, name="t", ranker=fresh, fresh=True, log=lambda _: None, sleep=lambda s: None)
    assert ev.load_run(path)["meta"]["settings"]["llm_effort"] == "low" and len(fresh.calls) == 1


def test_a_saved_run_from_another_dataset_is_refused(ds, three, tmp_path):
    path = tmp_path / "run.json"
    run(ds, three[:1], FakeRanker(good_reply(ds, three[0])), path)
    other = dataset([rest("Only One", cuisines=["Italian"])])
    with pytest.raises(ValueError, match="dataset_version"):
        ev.run_scenarios(three[:1], other, SETTINGS, path=path, name="t", ranker=FakeRanker(), log=lambda _: None)


def test_a_per_minute_limit_is_waited_out_and_retried(ds, three, tmp_path):
    path, clock = tmp_path / "run.json", Clock()
    ranker = FakeRanker(LLMFailure("rate_limit", GROQ_TPM), good_reply(ds, three[0]))
    outcome = run(ds, three[:1], ranker, path, clock=clock)
    record = ev.load_run(path)["results"]["T1"]
    assert outcome.status == "complete" and record["source"] == "ai" and record["attempts"] == 2
    assert 9 <= clock.slept[0] <= 10 and record["waited_seconds"] >= 9, "waited the 6.75 s Groq asked for, plus a margin"
    assert record["usage"]["calls"] == 1, "the failed call is not counted as the answer"


def test_a_413_over_the_minutes_tokens_is_waited_out_but_other_413s_abort(ds, three, tmp_path):
    over_minute = LLMFailure("request_too_large", "Error code: 413 - Request too large for model `x` ... on tokens per minute (TPM): "
                                                  "Limit 8000, Requested 8881, please reduce your message size and try again.")
    clock = Clock()
    ranker = FakeRanker(over_minute, good_reply(ds, three[0]))
    run(ds, three[:1], ranker, tmp_path / "a.json", clock=clock)
    record = ev.load_run(tmp_path / "a.json")["results"]["T1"]
    assert record["source"] == "ai" and record["attempts"] == 2 and clock.slept == [65]
    assert ev.parse_rate_limit(over_minute.message).describe() == "TPM, limit 8000"
    too_big = FakeRanker(LLMFailure("request_too_large", "Error code: 413 - the prompt is too long"))
    assert run(ds, three[:1], too_big, tmp_path / "b.json").status == "aborted"


def test_a_limit_that_keeps_coming_back_is_recorded_as_a_fallback(ds, three, tmp_path):
    path = tmp_path / "run.json"
    ranker = FakeRanker(*[LLMFailure("rate_limit", GROQ_TPM)] * 3)
    run(ds, three[:1], ranker, path)
    record = ev.load_run(path)["results"]["T1"]
    assert record["source"] == "fallback" and record["fallback_reason"] == "rate_limit" and record["attempts"] == 3
    assert "ai_answered" in [c["id"] for c in record["checks"] if not c["passed"]]


def test_the_daily_limit_stops_the_run_and_keeps_what_is_done(ds, three, tmp_path):
    path = tmp_path / "run.json"
    ranker = FakeRanker(good_reply(ds, three[0]), LLMFailure("rate_limit", GROQ_TPD))
    outcome = run(ds, three, ranker, path)
    assert outcome.status == "daily_limit" and outcome.pending == ["T2", "T3"] and "TPD" in outcome.message
    assert "org_" not in outcome.message
    assert list(ev.load_run(path)["results"]) == ["T1"]
    ranker = FakeRanker(good_reply(ds, three[1]), good_reply(ds, three[2]))  # tomorrow
    assert run(ds, three, ranker, path).status == "complete"


def test_a_token_budget_stops_before_a_scenario_that_could_exceed_it(ds, three, tmp_path):
    path = tmp_path / "run.json"
    ranker = FakeRanker(good_reply(ds, three[0], prompt=3000, out=2000))
    outcome = run(ds, three, ranker, path, max_tokens=12_000)  # 5,000 used, 8,000 reserved for the next
    assert outcome.status == "budget" and outcome.ran == ["T1"] and outcome.pending == ["T2", "T3"]
    assert outcome.tokens == 5000 and len(ranker.calls) == 1


def test_a_rejected_key_aborts_without_retrying(ds, three, tmp_path):
    ranker = FakeRanker(LLMFailure("auth", "401"))
    outcome = run(ds, three, ranker, tmp_path / "run.json")
    assert outcome.status == "aborted" and "auth" in outcome.message and len(ranker.calls) == 1 and outcome.ran == []


def test_a_bad_model_answer_is_a_finding_not_something_to_retry(ds, three, tmp_path):
    path = tmp_path / "run.json"
    ranker = FakeRanker(LLMFailure("invalid_output", "not json"), LLMFailure("invalid_output", "not json"))
    run(ds, three[:1], ranker, path)
    record = ev.load_run(path)["results"]["T1"]
    assert record["source"] == "fallback" and record["fallback_reason"] == "invalid_output"
    assert record["attempts"] == 1 and len(ranker.calls) == 2, "the service's own single retry, nothing more"


def test_the_pace_follows_the_tokens_used(ds, three, tmp_path):
    clock = Clock()
    ranker = FakeRanker(good_reply(ds, three[0], prompt=3000, out=3000), good_reply(ds, three[1]))
    run(ds, three[:2], ranker, tmp_path / "run.json", clock=clock)
    assert len(clock.slept) == 1 and 45 <= clock.slept[0] <= 60, clock.slept  # 6000 tokens at 8000 a minute


def test_the_record_holds_what_is_needed_to_review_and_recheck(ds, three, tmp_path):
    path = tmp_path / "run.json"
    run(ds, three[:1], FakeRanker(good_reply(ds, three[0])), path)
    r = ev.load_run(path)["results"]["T1"]
    assert r["status"] == "ok" and r["source"] == "ai" and r["candidates"] >= 5 and len(r["picks"]) == 5
    assert r["picks"][0]["explanation"] and r["raw_answer"]["picks"] and r["usage"]["prompt_tokens"] == 4000
    assert r["cost_usd"] == pytest.approx(ev.estimate_cost("openai/gpt-oss-120b", 4000, 3000))
    assert RecommendationResponse.model_validate(r["response"]).picks[0].restaurant.name


def test_rule_based_run_makes_no_calls_and_needs_no_key(ds, three, tmp_path):
    path = tmp_path / "rules.json"
    outcome = ev.run_scenarios(three, ds, SETTINGS, path=path, name="rules", ranker=None, ai=False, log=lambda _: None)
    run_ = ev.load_run(path)
    assert outcome.status == "complete" and run_["meta"]["ai"] is False
    assert all(r["source"] == "fallback" and r["usage"] is None and r["cost_usd"] is None for r in run_["results"].values())
    assert "ai_answered" not in {c["id"] for r in run_["results"].values() for c in r["checks"]}


def test_recheck_gives_the_same_answers_and_notices_a_changed_record(ds, three, tmp_path):
    path = tmp_path / "run.json"
    run(ds, three[:2], FakeRanker(good_reply(ds, three[0]), good_reply(ds, three[1])), path)
    saved = ev.load_run(path)
    again = ev.reevaluate(saved, three, ds, SETTINGS)
    assert {k: v["checks"] for k, v in again["results"].items()} == {k: v["checks"] for k, v in saved["results"].items()}
    saved["results"]["T1"]["response"]["picks"][0]["restaurant"]["cost_for_two"] = 450
    assert not next(c for c in ev.reevaluate(saved, three, ds, SETTINGS)["results"]["T1"]["checks"] if c["id"] == "facts_from_data")["passed"]


# --- Reports --------------------------------------------------------------------------------------------------------


def test_summary_compare_and_side_by_side(ds, three, tmp_path):
    a, b, rules = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "rules.json"
    run(ds, three, FakeRanker(*[good_reply(ds, s) for s in three]), a)
    ids_rev = lambda s: list(reversed([c.restaurant.id for c in ev.expected_for(s.preferences, ds, SETTINGS).candidates][:5]))  # noqa: E731
    clock = Clock()
    ev.run_scenarios(three, ds, replace(SETTINGS, llm_effort="low"), path=b, name="b", ranker=FakeRanker(*[reply(ids_rev(s)) for s in three]),
                     sleep=clock.sleep, clock=clock, log=lambda _: None)
    ev.run_scenarios(three, ds, SETTINGS, path=rules, name="rules", ranker=None, ai=False, log=lambda _: None)
    ra, rb, rr = ev.load_run(a), ev.load_run(b), ev.load_run(rules)

    s = ev.summarize(ra)
    assert s["scenarios"] == 3 and s["ai_ranked"] == 3 and s["fallbacks"] == 0 and s["llm_calls"] == 3
    assert s["prompt_tokens"] == 12000 and s["completion_tokens"] == 9000 and s["cost_usd"] > 0
    text = ev.format_summary(ra)
    assert "picks_are_candidates" in text and "Total 21,000 tokens" in text and "$" in text

    table = ev.compare({"a": ra, "b": rb})
    assert "| a | b |" in table and "same picks as a" in table and "same #1 as a" in table
    assert "100%" in table.split("same picks as a")[1].splitlines()[0], "the same five places, in another order"
    assert "| - | 0% |" in table.split("same #1 as a")[1].splitlines()[0]

    page = ev.side_by_side(ra, rr, ["T1", "T2"])
    assert "## T1" in page and "Rule-based" in page and "AI summary" in page and "- #1 " in page


def test_overlap():
    assert ev.overlap(["a", "b", "c"], ["c", "b", "x"]) == pytest.approx(2 / 3)
    assert ev.overlap([], ["a"]) == 1.0


# --- The command-line runner (found in Phase 6: it crashed when the daily limit stopped it at the first scenario) ---


def test_the_runner_stops_cleanly_when_the_limit_hits_before_anything_was_saved(monkeypatch, tmp_path, capsys):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import run_eval

    monkeypatch.setattr(run_eval, "prepare_environment", lambda: None)
    monkeypatch.setattr(run_eval, "results_path", lambda name: tmp_path / f"{name}.json")
    monkeypatch.setattr(run_eval, "build_settings", lambda args: replace(SETTINGS, groq_api_key="gsk_unused_key_for_this_test"))
    monkeypatch.setattr(run_eval, "load_dataset", lambda *a: dataset([rest("A")]))
    monkeypatch.setattr(
        run_eval, "run_scenarios",
        lambda *a, **k: ev.RunOutcome("daily_limit", pending=["S01"], message="daily limit reached at S01: TPD, limit 200000, used 197915"),
    )
    code = run_eval.main(["--name", "never_saved", "--scenarios", "S01"])
    out = capsys.readouterr()
    assert code == 3  # "stopped early", the same code as a stop after some scenarios
    assert "Traceback" not in out.out + out.err
    assert "Stopped early: daily limit reached at S01" in out.out and "Nothing was saved yet" in out.out
    assert "--name never_saved --scenarios S01" in out.out  # says how to carry on
    assert not (tmp_path / "never_saved.json").exists()
