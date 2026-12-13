"""Tests for Phase 2: filtering, relaxation, pre-ranking, the fallback and the service.
Edge cases P2-01 to P2-40 (edge-case.md). Small hand-made datasets; no network.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pandas as pd
import pytest
from pydantic import ValidationError

from helpers import FILLER, SETTINGS, dataset, make_frame, many, names, prefs, rest, run
from recommender import filtering
from recommender.config import RESTAURANTS_PARQUET_PATH, load_settings
from recommender.data import DataUnavailableError, Dataset, load_dataset
from recommender.fallback import explain, pick_top
from recommender.filtering import Limits, _relax_step, resolve_cuisines, resolve_location
from recommender.models import Candidate, Preferences
from recommender.service import recommend

# --- 3.1 Input validation (P2-01 to P2-06) -------------------------------------------


def test_bad_budget_names_allowed_values():  # P2-01
    with pytest.raises(ValidationError) as info:
        prefs(budget="cheap")
    text = str(info.value)
    assert "'low'" in text and "'medium'" in text and "'high'" in text


def test_budget_is_case_insensitive():
    assert prefs(budget=" Medium ").budget == "medium"


@pytest.mark.parametrize("value", [-0.1, 5.1, "abc", math.nan, math.inf])
def test_bad_min_rating(value):  # P2-02
    with pytest.raises(ValidationError):
        prefs(min_rating=value)


def test_min_rating_zero_passes_all_rated_but_not_unrated():  # P2-03
    rows = [rest("Low", rating=1.8), rest("High", rating=4.8), rest("New", rating=None)] + many(8)
    response = run(rows, min_rating=0.0)
    assert response.candidates_considered == 10
    assert response.relaxations == []
    unrated = run(rows, min_rating=0.0, include_unrated=True)
    assert unrated.candidates_considered == 11


def test_min_rating_five_triggers_relaxation():  # P2-04
    response = run(many(10, rating=4.4), min_rating=5.0)
    assert [r.kind for r in response.relaxations] == ["rating"]
    assert response.relaxations[0].relaxed == "4.4"
    assert len(response.picks) == 5


@pytest.mark.parametrize("value", ["", "   ", None])
def test_empty_free_text_is_ignored(value):  # P2-05
    assert prefs(free_text=value).free_text == ""


def test_long_free_text_is_cut():  # P2-06
    assert len(prefs(free_text="x" * 2000).free_text) == 500


def test_extras_are_normalized_and_validated():
    assert prefs(extras=["Family-friendly", "quick service", "family_friendly"]).extras == [
        "family_friendly", "quick_service"
    ]
    with pytest.raises(ValidationError):
        prefs(extras=["rooftop"])


def test_cuisine_list_is_cleaned():
    assert prefs(cuisines=[" Italian ", "italian", "", "North  Indian"]).cuisines == ["Italian", "North Indian"]


# --- 3.2 Location (P2-07 to P2-12) ---------------------------------------------------

LOCATION_ROWS = [
    rest("A", "Koramangala 5th Block", areas=["Koramangala 5th Block", "BTM"]),
    rest("B", "BTM", areas=["BTM"]),
    rest("C", "Domlur", areas=["Old Airport Road", "Indiranagar"]),
    rest("D", "Domlur", areas=["Old Airport Road"]),
    rest("E", "HSR", areas=["HSR"]),
    rest("F", "Banashankari", areas=["Banashankari"]),
]


def test_location_case_and_spaces():  # P2-07
    ds = dataset(LOCATION_ROWS)
    match = resolve_location("  koramangala   5TH block ", ds)
    assert (match.kind, match.name) == ("area", "Koramangala 5th Block")


@pytest.mark.parametrize("text", ["Bangalore", "bengaluru", "Bangalore City", "Anywhere in Bangalore"])
def test_city_names_mean_anywhere(text):  # P2-08
    assert resolve_location(text, dataset(LOCATION_ROWS)).kind == "anywhere"


@pytest.mark.parametrize("text", ["Delhi", "New Delhi", "mumbai", "Delhi NCR"])
def test_other_cities_are_not_covered(text):  # P2-09
    response = run(LOCATION_ROWS, location=text)
    assert response.status == "city_not_covered"
    assert "Only Bangalore is covered" in response.message
    assert response.picks == [] and response.candidates_considered == 0


def test_unknown_location_suggests_close_matches():  # P2-10
    ds = dataset(LOCATION_ROWS + [rest("G", "Koramangala", areas=["Koramangala 5th Block"])])
    typo = resolve_location("Koramangla", ds)
    assert typo.kind == "unknown"
    assert typo.suggestions[0] == "Koramangala"
    assert len(typo.suggestions) <= 3
    # No substring matching: "HSR Layout" is not silently taken as "HSR".
    layout = resolve_location("HSR Layout", ds)
    assert layout.kind == "unknown" and "HSR" in layout.suggestions
    response = recommend(prefs(location="HSR Layout"), dataset=ds, settings=SETTINGS)
    assert response.status == "unknown_location" and "Did you mean" in response.message


def test_name_that_is_locality_and_area_matches_both_once():  # P2-11
    rows = [
        rest("Located here", "BTM", areas=["BTM"]),
        rest("Listed here", "Jayanagar", areas=["Jayanagar", "BTM"]),
        rest("Elsewhere", "Jayanagar", areas=["Jayanagar"]),
    ]
    response = run(rows, location="btm")
    assert sorted(names(response)) == ["Listed here", "Located here"]
    assert len(names(response)) == len(set(names(response)))


def test_locality_widens_to_all_its_areas():  # P2-12
    ds = dataset(LOCATION_ROWS)
    match = resolve_location("Domlur", ds)
    assert match.kind == "locality"
    assert set(match.widen_to) == {"Old Airport Road", "Indiranagar"}


def test_locality_areas_ignore_rare_listings():
    rows = [rest(f"Dom {i}", "Domlur", areas=["Old Airport Road"]) for i in range(9)]
    rows.append(rest("Dom wide", "Domlur", areas=["Old Airport Road", "Whitefield"]))  # 10%: ignored
    assert resolve_location("Domlur", dataset(rows)).widen_to == ("Old Airport Road",)


# --- 3.3 Cuisine (P2-13 to P2-18) ----------------------------------------------------

CUISINE_ROWS = [
    rest("Pasta Place", cuisines=["Italian", "Continental"]),
    rest("Curry House", cuisines=["North Indian"]),
    rest("Dosa Corner", cuisines=["South Indian"]),
    rest("No Cuisine", cuisines=[]),
    rest("Far Sushi", "Whitefield", cuisines=["Sushi"]),
]


def test_no_cuisine_means_no_filter():  # P2-13
    assert run(CUISINE_ROWS).candidates_considered == 4


def test_cuisine_is_case_insensitive():  # P2-14
    assert names(run(CUISINE_ROWS, cuisines=["italian"])) == ["Pasta Place"]


def test_unknown_cuisine_is_reported():  # P2-15
    response = run(CUISINE_ROWS, cuisines=["Ethiopian"])
    assert response.status == "unknown_cuisine"
    assert '"Ethiopian"' in response.message


def test_cuisine_elsewhere_gives_no_matches_with_local_cuisines():  # P2-16
    response = run(CUISINE_ROWS, cuisines=["Sushi"])
    assert response.status == "no_matches"
    assert "Sushi" in response.message
    assert any("Most common in Indiranagar" in s and "North Indian" in s for s in response.suggestions)
    assert any("Anywhere in Bangalore" in s for s in response.suggestions)


def test_broad_cuisine_suggests_names_containing_it():  # P2-17
    match = resolve_cuisines(["Indian"], dataset(CUISINE_ROWS + [rest("X", cuisines=["Iranian"])]))
    assert match.unknown == ("Indian",)
    assert set(match.suggestions) == {"North Indian", "South Indian"}


def test_every_cuisine_selected_is_no_filter():  # P2-18
    ds = dataset(CUISINE_ROWS)
    every = run(ds, cuisines=ds.cuisines())
    assert sorted(names(every)) == sorted(names(run(ds)))
    assert "No Cuisine" in names(every)


# --- 3.4 Rating and unrated restaurants (P2-19 to P2-22) -----------------------------


def test_rating_equal_to_minimum_passes():  # P2-19
    rows = [rest("Exactly", rating=4.0)] + many(8, rating=4.5)
    response = run(rows, min_rating=4.0)
    assert response.candidates_considered == 9
    assert response.relaxations == []


def test_floating_point_ratings_are_rounded():  # P2-20
    rows = [rest("Almost four", rating=3.9999)] + many(8, rating=4.5)
    response = run(rows, min_rating=4.0)
    assert response.candidates_considered == 9
    assert response.relaxations == []


def test_unrated_pass_but_rank_after_all_rated():  # P2-21
    rows = [rest("Brand new", rating=None, votes=0, tags=["family_dining"])] + many(8, rating=4.6)
    response = recommend(
        prefs(min_rating=4.5, include_unrated=True, extras=["family_friendly"]),
        dataset=dataset(rows),
        settings=replace(SETTINGS, results_n=10),
    )
    assert names(response)[-1] == "Brand new"
    assert response.picks[-1].explanation.startswith("New, not yet rated")
    assert response.relaxations == []


def test_unrated_excluded_when_option_off():  # P2-22
    rows = [rest("Brand new", rating=None, votes=0)] + many(3, rating=2.0)
    response = run(rows, min_rating=0.0, include_unrated=False)
    assert "Brand new" not in names(response)


# --- 3.5 Relaxation (P2-23 to P2-30) -------------------------------------------------


def test_exactly_eight_needs_no_relaxation():  # P2-23
    rows = many(8, rating=4.5) + many(5, "Lower", rating=3.8)
    assert run(rows, min_rating=4.0).relaxations == []
    seven = many(7, rating=4.5) + many(5, "Lower", rating=3.8)
    assert [r.kind for r in run(seven, min_rating=4.0).relaxations] == ["rating"]


def test_stops_after_the_first_step_that_is_enough():  # P2-24
    rows = many(5, rating=4.5) + many(5, "Lower", rating=3.8) + many(10, "Dear", rating=4.5, cost=900)
    response = run(rows, min_rating=4.0)
    assert [(r.kind, r.relaxed) for r in response.relaxations] == [("rating", "3.7")]


def test_rating_floor_is_zero():  # P2-25
    limits = _relax_step("rating", Limits(0.2, ("medium",)), resolve_location("x", dataset(many(1))))
    assert limits.min_rating == 0.0
    assert _relax_step("rating", Limits(0.0, ("medium",)), None) is None


def test_high_budget_has_no_band_above():  # P2-26
    response = run(many(3, cost=900, rating=4.5), budget="high", min_rating=4.0)
    assert "budget" not in [r.kind for r in response.relaxations]


def test_no_area_step_for_anywhere_or_areas():  # P2-27
    rows = many(3, location="BTM", areas=["BTM"])
    for location in ("Anywhere in Bangalore", "BTM"):
        assert "location" not in [r.kind for r in run(rows, location=location).relaxations]


def test_few_candidates_are_not_padded():  # P2-28
    response = run(many(3, rating=4.5), min_rating=4.0)
    assert len(response.picks) == 3
    assert response.status == "ok"


def test_zero_candidates_is_no_matches():  # P2-29
    rows = many(5, cuisines=["Chinese"]) + [rest("WF", "Whitefield", cuisines=["Thai"])]
    response = run(rows, cuisines=["Chinese"], location="Whitefield")
    assert response.status == "no_matches"
    assert response.picks == []
    assert response.suggestions


def test_per_restaurant_caveats_after_relaxing():  # P2-30
    # 3 exact + 1 lower-rated + 4 pricier = 8 only with both the rating and budget relaxed.
    rows = many(3, "Good", rating=4.5) + [rest("Lower", rating=3.8)] + many(4, "Pricey", rating=4.6, cost=900)
    response = recommend(
        prefs(min_rating=4.0),
        dataset=dataset(rows),
        settings=replace(SETTINGS, results_n=10),
    )
    by_name = {p.restaurant.name: p for p in response.picks}
    assert by_name["Good 00"].caveats == []
    assert by_name["Lower"].caveats == ["Rated 3.8, below your 4.0 minimum"]
    assert by_name["Pricey 00"].caveats == ["₹900 for two, above your medium budget (₹301–700)"]
    assert [(r.kind, r.relaxed) for r in response.relaxations] == [("rating", "3.7"), ("budget", "high")]
    # Exact matches come first, relaxed ones after.
    assert names(response)[:3] == [f"Good 0{i}" for i in range(3)]


def test_unneeded_earlier_relaxations_are_undone():
    """Koramangala case: only widening the area helps, so the rating and budget stay as asked."""
    rows = [rest("Tiny", "Koramangala", areas=["Koramangala 5th Block"])]
    rows += many(12, "Block", location="Koramangala 5th Block", areas=["Koramangala 5th Block"], rating=4.4)
    rows += [rest("Pricey", "Koramangala", areas=["Koramangala 5th Block"], cost=1500, rating=4.9)]
    response = run(rows, location="Koramangala", min_rating=4.0)
    assert [r.kind for r in response.relaxations] == ["location"]
    assert names(response)[0] == "Tiny"
    assert "Pricey" not in names(response)
    assert response.picks[1].caveats == ["In Koramangala 5th Block, near Koramangala"]


def test_restaurants_located_in_the_place_rank_before_listed_only():
    rows = [rest("Listed only", "Banashankari", areas=["Jayanagar"], rating=4.9, votes=5000)]
    rows += many(8, "Local", location="Jayanagar", areas=["Jayanagar"], rating=4.1)
    response = run(rows, location="Jayanagar")
    assert names(response)[0] == "Local 00"
    assert "Listed only" not in names(response)  # 8 locals fill the 5 picks


# --- 3.6 Pre-ranking (P2-31 to P2-36) ------------------------------------------------


def test_ties_broken_by_votes_then_name_then_id():  # P2-31
    rows = [rest("Beta", rating=4.0, votes=100), rest("Alpha", rating=4.0, votes=100), rest("Gamma", rating=4.0, votes=150)]
    assert names(run(rows)) == ["Gamma", "Alpha", "Beta"]
    assert names(run(rows)) == names(run(rows))  # same on every run


def test_vote_weighting_beats_a_few_high_votes():  # P2-32
    rows = [rest("Few votes", rating=4.9, votes=3), rest("Many votes", rating=4.4, votes=3000)] + FILLER
    assert names(run(rows))[:2] == ["Many votes", "Few votes"]


def test_chain_limit_in_candidates_and_picks():  # P2-33
    rows = [rest("Domino's Pizza", rating=4.8, votes=900, address=f"{i} Road") for i in range(6)]
    rows += many(6, "Other", rating=4.0)
    response = run(rows)
    assert names(response).count("Domino's Pizza") == 1
    sel = filtering.select_candidates(
        prefs(), resolve_location("Indiranagar", dataset(rows)), resolve_cuisines([], dataset(rows)), dataset(rows),
        candidates_k=25, results_n=5, prior_votes=50, low_max=300, medium_max=700,
    )
    assert [c.restaurant.name for c in sel.candidates].count("Domino's Pizza") == 2


def test_chain_fills_in_when_nothing_else():  # P2-33
    rows = [rest("Domino's Pizza", rating=4.8, address=f"{i} Road") for i in range(6)]
    assert names(run(rows)) == ["Domino's Pizza"] * 5


def test_extras_boost_is_capped():  # P2-34
    rows = [
        rest("Tagged", rating=3.2, votes=500, tags=["family_dining", "quick_service", "delivers", "table_booking"]),
        rest("Better", rating=4.5, votes=500),
    ] + FILLER
    extras = ["family_friendly", "quick_service", "delivery", "table_booking"]
    assert names(run(rows, extras=extras, location="Indiranagar")) == ["Better", "Tagged"]
    assert filtering.extras_boost(pd.Series([4.0]).to_numpy())[0] == pytest.approx(filtering.EXTRAS_BOOST_CAP)


def test_extras_break_close_calls():
    # A requested extra outweighs a 0.1 rating gap at similar vote counts.
    rows = [rest("Plain", rating=4.1, votes=500), rest("Family", rating=4.0, votes=500, tags=["family_dining"])] + FILLER
    assert names(run(rows, extras=["family_friendly"])) == ["Family", "Plain"]
    assert names(run(rows)) == ["Plain", "Family"]


def test_mean_rating_uses_rated_only():  # P2-35
    ds = dataset([rest("A", rating=4.0), rest("B", rating=3.0), rest("C", rating=None)])
    assert ds.rating_mean == pytest.approx(3.5)


def test_fewer_than_k_all_used():  # P2-36
    assert run(many(12)).candidates_considered == 12


def test_k_caps_candidates():
    assert run(many(40)).candidates_considered == SETTINGS.candidates_k


# --- 3.7 Data loading and templates (P2-37 to P2-40) ---------------------------------


def test_missing_dataset_says_how_to_build_it(tmp_path):  # P2-37
    with pytest.raises(DataUnavailableError, match="build_dataset.py"):
        load_dataset(tmp_path / "restaurants.parquet")


def test_old_schema_asks_for_rebuild():  # P2-38
    old = make_frame(many(2)).drop(columns=["tags", "name_key"])
    with pytest.raises(DataUnavailableError, match="older build.*tags"):
        Dataset.from_frame(old)


def test_budget_limit_mismatch_asks_for_rebuild():
    ds = dataset(many(3, cost=350))  # low under 400/800, medium under 300/700
    other = replace(SETTINGS, budget_low_max=400, budget_medium_max=800)
    with pytest.raises(DataUnavailableError, match="BUDGET_LOW_MAX=400"):
        recommend(prefs(), dataset=ds, settings=other)


def test_requests_never_change_the_shared_frame():  # P2-39
    ds = dataset(LOCATION_ROWS + CUISINE_ROWS + many(20, rating=3.0))
    before = ds.frame.copy(deep=True)
    for kw in [
        {}, {"location": "Domlur", "min_rating": 4.9}, {"cuisines": ["Sushi"]},
        {"include_unrated": True, "extras": ["delivery"]}, {"location": "Delhi"},
    ]:
        run(ds, **kw)
    pd.testing.assert_frame_equal(ds.frame, before)


def test_template_with_missing_values():  # P2-40
    rows = [rest("Sparse", rating=None, cost=None, cuisines=["A", "B", "C", "D", "E", "F", "G"])]
    ds = dataset(rows)
    response = recommend(prefs(include_unrated=True, budget="low"), dataset=ds, settings=SETTINGS)
    assert response.status == "no_matches"  # no cost: fails every budget (P1-39)
    candidate = Candidate(
        restaurant=filtering.restaurant_from_row(ds.frame.iloc[0]), score=None, matched_extras=[], caveats=[]
    )
    text = explain(candidate, resolve_cuisines([], ds))
    assert text == "New, not yet rated; serves A, B, C and 4 more; Cost not listed."


def test_template_with_full_values():
    ds = dataset([rest("Full", rating=4.3, votes=1200, cost=600, cuisines=["North Indian"], tags=["family_dining"])])
    response = recommend(prefs(extras=["family_friendly"]), dataset=ds, settings=SETTINGS)
    assert response.picks[0].explanation == (
        "Rated 4.3 from 1,200 votes; serves North Indian; ₹600 for two; "
        "family-friendly (inferred from restaurant type)."
    )
    assert "family-friendly (inferred)" in response.picks[0].matched_preferences


def test_requested_cuisines_listed_first():
    ds = dataset([rest("Mixed", cuisines=["Chinese", "Thai", "Momos", "Italian"])])
    response = recommend(prefs(cuisines=["italian"]), dataset=ds, settings=SETTINGS)
    assert "serves Italian, Chinese, Thai and 1 more" in response.picks[0].explanation


def test_response_shape_and_summary():
    response = run(many(10, rating=4.2) + FILLER, cuisines=["North Indian"])
    assert response.status == "ok" and response.source == "fallback"
    assert [p.rank for p in response.picks] == [1, 2, 3, 4, 5]
    assert response.summary.startswith("5 picks for North Indian food in Indiranagar on a medium budget")


def test_pick_top_keeps_order():
    ds = dataset(many(3))
    cands = [
        Candidate(restaurant=filtering.restaurant_from_row(ds.frame.iloc[i]), score=1.0, matched_extras=[], caveats=[])
        for i in range(3)
    ]
    assert pick_top(cands, 2) == cands[:2]


# --- The real dataset (skipped until build_dataset.py has run) -----------------------

real_data = pytest.mark.skipif(not RESTAURANTS_PARQUET_PATH.exists(), reason="run scripts/build_dataset.py first")


@real_data
def test_real_data_plan_query_gives_five_sensible_results():
    settings = load_settings()
    response = recommend(
        Preferences(location="Koramangala", budget="medium", cuisines=["Italian"], min_rating=4.0),
        settings=settings,
        use_ai=False,
    )
    assert response.status == "ok" and len(response.picks) == 5
    for pick in response.picks:
        r = pick.restaurant
        assert "Italian" in r.cuisines and r.rating >= 4.0 and r.budget_band == "medium"
        assert "Koramangala" in (r.location or "")


@real_data
def test_real_data_localities_and_cuisines_for_dropdowns():
    ds = load_dataset()
    assert len(ds.localities()) == 93
    assert "Koramangala 5th Block" in ds.localities() and "Italian" in ds.cuisines()
