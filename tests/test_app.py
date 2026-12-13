"""The Streamlit app, run headless with `streamlit.testing.v1.AppTest`. Edge cases P4-01 to P4-19.

The app runs against a small hand-made dataset and a scripted ranker, so nothing here needs
the real data, a key or a network. Visual checks (layout, mobile, fonts) are manual.
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import replace
from pathlib import Path

import pytest
import streamlit as st
from helpers import SETTINGS, FakeRanker, dataset, rest, reply
from streamlit.testing.v1 import AppTest

from recommender.cache import ResultCache
from recommender.data import DataUnavailableError
from recommender.llm import LLMFailure
from recommender.models import ANYWHERE, Preferences, Recommendation, RecommendationResponse, Restaurant

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app" / "streamlit_app.py"
CSS = ROOT / "app" / "styles.css"
KEY = "gsk_this_must_never_reach_a_page_0123456789"
FIND = "Find restaurants"


# --- Scaffolding -------------------------------------------------------------------------


def italian(n: int, location: str = "Indiranagar", **kw) -> list[dict]:
    rows = []
    for i in range(n):
        fields = {"cuisines": ["Italian", "Cafe"], "rating": 4.6 - i * 0.1, "votes": 400 + i, **kw}
        rows.append(rest(f"Trattoria {i}", location, **fields))
    return rows


STANDARD = [
    *italian(9),
    *[rest(f"Dosa Hut {i}", "Koramangala 5th Block", areas=["Koramangala"], cuisines=["South Indian"], cost=200,
           rating=4.2, votes=300) for i in range(3)],
    *[rest(f"Wok {i}", "Whitefield", cuisines=["Chinese"], cost=900, rating=3.9, votes=120) for i in range(9)],
]
IDS = [f"r_{i:04d}" for i in range(9)]  # the nine Indiranagar Italian places, best rated first


class Harness:
    """One app run: the patched modules, the fake ranker and the AppTest."""

    def __init__(self, monkeypatch, rows, ranker, keyed):
        settings = replace(SETTINGS, groq_api_key=KEY if keyed else None)
        ds = dataset(rows)
        self.ranker = ranker
        self.cache = ResultCache()
        self.monkeypatch = monkeypatch
        st.cache_resource.clear()
        monkeypatch.setattr("recommender.config.prepare_environment", lambda *a, **k: None)  # no .env
        monkeypatch.setattr("recommender.config.load_settings", lambda *a, **k: settings)
        monkeypatch.setattr("recommender.data.load_dataset", lambda *a, **k: ds)
        monkeypatch.setattr("recommender.service._default_ranker", lambda s: ranker if s.groq_api_key else None)
        monkeypatch.setattr("recommender.service.default_cache", lambda s: self.cache)

    def new(self) -> AppTest:
        return AppTest.from_file(str(APP), default_timeout=30)

    def start(self) -> AppTest:
        at = self.new().run()
        assert not at.exception, at.exception
        return at


@pytest.fixture
def harness(monkeypatch):
    def make(rows=None, ranker=None, keyed=None):
        keyed = ranker is not None if keyed is None else keyed
        return Harness(monkeypatch, STANDARD if rows is None else rows, ranker, keyed)

    yield make
    st.cache_resource.clear()


def find_button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def search(at: AppTest, **choices) -> AppTest:
    """Set widgets by key, press Find restaurants and run."""
    for key, value in choices.items():
        widget = at.session_state  # keys of the form's widgets live in session state
        widget[key] = value
    find_button(at, FIND).click()
    at.run()
    assert not at.exception, at.exception
    return at


def page(at: AppTest) -> str:
    """All visible text of the page except the fixed style and skeleton blocks."""
    parts: list[str] = []
    for el in (*at.markdown, *at.caption, *at.subheader, *at.info, *at.warning, *at.error, *at.success):
        value = el.value
        if "<style>" in value or 'class="sk-card"' in value:
            continue
        parts.append(value)
    parts += [b.label for b in at.button]
    return "\n".join(parts)


def plain(at: AppTest) -> str:
    """`page()` with the markdown backslash escapes removed, as a visitor reads it."""
    return re.sub(r"\\(.)", r"\1", page(at))


def cards(at: AppTest) -> list[str]:
    return [s.value for s in at.subheader if s.value.startswith(":primary[#")]


def raw_markdown(at: AppTest) -> list[str]:
    return [m.value for m in at.markdown if "<style>" not in m.value and 'class="sk-card"' not in m.value]


# --- First load, form defaults ----------------------------------------------------------------------


def test_first_load_shows_the_form_and_nothing_else(harness):  # P4-02
    ranker = FakeRanker()
    at = harness(ranker=ranker).start()
    assert cards(at) == []
    assert "Find restaurants" in [b.label for b in at.button]
    assert any("Choose your preferences" in i.value for i in at.info)
    assert ranker.calls == []


def test_form_defaults(harness):
    at = harness().start()
    assert at.selectbox(key="pref_location").value == ANYWHERE
    assert at.radio(key="pref_budget").value == "medium"
    assert at.multiselect(key="pref_cuisines").value == []
    assert at.slider(key="pref_min_rating").value == 3.5
    assert at.checkbox(key="pref_include_unrated").value is False
    assert at.text_area(key="pref_free_text").value == ""
    for extra in ("family_friendly", "delivery", "quick_service", "table_booking"):
        assert at.checkbox(key=f"pref_extra_{extra}").value is False


def test_location_list_has_each_name_once_with_anywhere_first(harness):  # P4-06
    rows = [
        rest("A", "Indiranagar", areas=["Indiranagar"]),   # a locality named like its area
        rest("B", "Indiranagar", areas=["Indiranagar"]),
        rest("C", "Koramangala 5th Block", areas=["Koramangala"]),
    ]
    options = harness(rows=rows).start().selectbox(key="pref_location").options
    assert options[0] == ANYWHERE
    assert len(options) == len({o.casefold() for o in options})
    assert {"Indiranagar", "Koramangala", "Koramangala 5th Block"} <= set(options)


def test_cuisine_list_is_alphabetical_and_searchable(harness):  # P4-05
    at = harness().start()
    options = at.multiselect(key="pref_cuisines").options
    assert options == sorted(options, key=str.casefold)
    assert "Italian" in options


def test_budget_labels_come_from_the_settings(harness):  # P4-07
    labels = harness().start().radio(key="pref_budget").options
    assert labels == ["Low · up to ₹300", "Medium · ₹301–700", "High · over ₹700"]


def test_free_text_box_has_a_length_limit(harness):  # P4-04
    assert harness().start().text_area(key="pref_free_text").max_chars == 500


def test_a_location_that_left_the_data_resets_to_anywhere(harness):  # P4-01
    h = harness()
    at = h.new()
    at.session_state["pref_location"] = "Gone Place"
    at.run()
    assert at.selectbox(key="pref_location").value == ANYWHERE


# --- Searching ----------------------------------------------------------------------------------------------


def test_choices_reach_the_request(harness, monkeypatch):
    seen: list[Preferences] = []
    from recommender import service

    real = service.recommend

    def spy(prefs, **kw):
        seen.append(prefs)
        return real(prefs, **kw)

    monkeypatch.setattr("recommender.service.recommend", spy)
    at = harness().start()
    search(
        at,
        pref_location="Indiranagar", pref_budget="medium", pref_cuisines=["Italian"], pref_min_rating=4.0,
        pref_include_unrated=True, pref_extra_delivery=True, pref_free_text="  a quiet corner  ",
    )
    assert len(seen) == 1
    p = seen[0]
    assert (p.location, p.budget, p.cuisines, p.min_rating, p.include_unrated) == (
        "Indiranagar", "medium", ["Italian"], 4.0, True,
    )
    assert p.extras == ["delivery"]
    assert p.free_text == "a quiet corner"


def test_ai_results_are_shown_as_cards_in_the_models_order(harness):
    ranker = FakeRanker(reply(IDS[:5][::-1], summary="Cosy Italian spots.", explanation="{id} is lovely."))
    at = harness(ranker=ranker).start()
    search(at, pref_location="Indiranagar", pref_cuisines=["Italian"], pref_min_rating=0.0)
    assert len(ranker.calls) == 1
    assert [c.split("] ", 1)[1] for c in cards(at)] == [f"Trattoria {i}" for i in (4, 3, 2, 1, 0)]
    text = page(at)
    assert "AI\\-ranked" in text
    assert "Cosy Italian spots" in text
    assert "r\\_0004 is lovely" in text
    assert "unavailable" not in text


def test_the_api_key_never_reaches_the_page(harness):  # P4-15
    ranker = FakeRanker(reply(IDS[:5]))
    at = harness(ranker=ranker).start()
    search(at, pref_location="Indiranagar")
    everything = repr([(type(e).__name__, getattr(e, "value", None), getattr(e, "label", None)) for e in at.main])
    assert KEY not in everything
    assert at.exception == []


def test_no_key_shows_the_fallback_note(harness):  # P4-14
    at = harness(keyed=False).start()
    search(at, pref_location="Indiranagar", pref_cuisines=["Italian"])
    assert len(cards(at)) == 5
    notes = " ".join(i.value for i in at.info)
    assert "ranked by rating" in notes and "unavailable" in notes
    assert "Ranked by rating" in page(at)


def test_an_ai_failure_shows_the_fallback_note_and_five_cards(harness):  # P4-14, P0-03
    ranker = FakeRanker(LLMFailure("rate_limit", "429 slow down"))
    at = harness(ranker=ranker).start()
    search(at, pref_location="Indiranagar", pref_cuisines=["Italian"])
    assert len(cards(at)) == 5
    notes = " ".join(i.value for i in at.info)
    assert "unavailable" in notes
    assert "busy" in notes  # the rate-limit hint
    assert "429" not in page(at)


def test_fewer_than_five_results_are_not_padded(harness):  # P4-08
    rows = [*italian(3), *STANDARD[9:]]
    at = harness(rows=rows).start()
    search(at, pref_location="Indiranagar", pref_cuisines=["Italian"], pref_min_rating=0.0)
    assert len(cards(at)) == 3
    assert "Only 3 restaurants matched" in page(at)


def bare_restaurant(**kw) -> Restaurant:
    fields = dict(
        id="r_x", name="Fresh Place", address=None, location=None, areas=[], listing_types=[], cuisines=[],
        cost_for_two=None, budget_band=None, rating=None, votes=0, is_new=True, rest_type=[], dish_liked=[],
        online_order=None, book_table=None, tags=[], review_snippets=[],
    )
    return Restaurant(**{**fields, **kw})


def test_missing_values_never_print_none_or_nan(harness, monkeypatch):  # P4-09
    """A card for a place with no rating, no votes, no cost, no location and no cuisines."""
    pick = Recommendation(rank=1, restaurant=bare_restaurant(), explanation="A new place.", matched_preferences=[], caveats=[])
    response = RecommendationResponse(status="ok", picks=[pick], summary="", source="fallback", fallback_reason="ai_disabled")
    monkeypatch.setattr("recommender.service.recommend", lambda prefs, **kw: response)
    at = harness().start()
    search(at, pref_location=ANYWHERE)
    text = plain(at)
    assert "Fresh Place" in text
    assert "New: not yet rated" in text
    assert "Cost not listed" in text
    assert "Location not listed" in text
    assert not re.search(r"\bNone\b|\bnan\b|\bNaN\b", text)


def test_an_old_restaurant_without_a_rating_says_not_rated(harness, monkeypatch):  # P4-09
    pick = Recommendation(
        rank=1, restaurant=bare_restaurant(is_new=False, votes=1, cost_for_two=450, budget_band="medium"),
        explanation="Listed only.", matched_preferences=[], caveats=["No rating in the data."],
    )
    response = RecommendationResponse(status="ok", picks=[pick], summary="", source="fallback", fallback_reason="ai_disabled")
    monkeypatch.setattr("recommender.service.recommend", lambda prefs, **kw: response)
    at = harness().start()
    search(at, pref_location=ANYWHERE)
    text = plain(at)
    assert "Not rated" in text and "₹450 for two" in text and "No rating in the data" in text


def test_ratings_are_also_written_as_text(harness):  # P4-18
    at = harness().start()
    search(at, pref_location="Indiranagar", pref_cuisines=["Italian"])
    assert re.search(r"4\\\.\d out of 5", page(at))


def test_two_branches_with_one_name_show_their_localities(harness):  # P4-10
    rows = [
        rest("Truffles", "Koramangala 5th Block", cuisines=["Burger"], rating=4.5, votes=900),
        rest("Truffles", "Indiranagar", cuisines=["Burger"], rating=4.4, votes=800),
        *STANDARD,
    ]
    at = harness(rows=rows).start()
    search(at, pref_location=ANYWHERE, pref_cuisines=["Burger"])
    text = page(at)
    assert text.count("Truffles") == 2
    assert "Koramangala 5th Block" in text and "Indiranagar" in text


def test_widened_searches_are_explained(harness):  # P4-13
    rows = [*italian(2, rating=4.0)]  # nothing rated 4.5 or more, and fewer than eight places
    at = harness(rows=rows).start()
    search(at, pref_location="Indiranagar", pref_cuisines=["Italian"], pref_min_rating=4.5)
    assert any("We widened your search" in w.value for w in at.warning)
    assert len(cards(at)) == 2


def test_pressing_find_twice_uses_the_cache(harness):  # P4-03
    ranker = FakeRanker(reply(IDS[:5]))  # a second call would raise IndexError and fall back
    at = harness(ranker=ranker).start()
    search(at, pref_location="Indiranagar")
    first = cards(at)
    search(at, pref_location="Indiranagar")
    assert len(ranker.calls) == 1
    assert cards(at) == first


def test_each_visitor_has_their_own_results(harness):  # P4-19
    h = harness(keyed=False)
    one, two = h.start(), h.start()
    search(one, pref_location="Indiranagar", pref_cuisines=["Italian"])
    two.run()
    assert len(cards(one)) == 5
    assert cards(two) == []
    assert two.selectbox(key="pref_location").value == ANYWHERE


# --- Text from the model and the data ---------------------------------------------------------------------------

HOSTILE = '<script>alert(1)</script> **bold** _it_ [click](http://evil.example) `code` | # &amp; ![i](x)'


def test_hostile_text_is_shown_as_plain_text(harness):  # P4-12
    rows = [rest(HOSTILE, "Indiranagar", cuisines=[HOSTILE], rating=4.5, votes=500, rest_type=[HOSTILE]),
            *italian(8)]
    ranker = FakeRanker(reply(IDS[:5], summary=HOSTILE, explanation=HOSTILE, matched=(HOSTILE,)))
    # Put the hostile place first in the AI order: it is the best rated, so it is r_0000.
    at = harness(rows=rows, ranker=ranker).start()
    search(at, pref_location="Indiranagar", pref_min_rating=0.0)
    shown = raw_markdown(at) + [s.value for s in at.subheader]
    hostile = [v for v in shown if "script" in v]
    assert hostile, "the hostile text should have been rendered somewhere"
    for value in hostile:
        # Every markdown and HTML control character is backslash-escaped, so none is live.
        stripped = re.sub(r"\\.", "", value)
        assert "<" not in stripped and "[click]" not in stripped and "`" not in stripped
        assert "**bold**" not in stripped and "![" not in stripped
    assert [m for m in at.markdown if m.allow_html and "<style>" not in m.value and 'class="sk-card"' not in m.value] == []


def test_only_the_two_fixed_blocks_may_be_html(harness):  # P4-12
    ranker = FakeRanker(reply(IDS[:5]))
    at = harness(ranker=ranker).start()
    search(at, pref_location="Indiranagar")
    html = [m.value for m in at.markdown if m.allow_html]
    assert html, "the style block is expected"
    for value in html:
        assert value.lstrip().startswith("<style>") or 'class="sk-card"' in value


def test_the_source_never_uses_other_html_paths():  # P4-12
    """unsafe_allow_html only for STYLE_BLOCK and progress_html(...); no st.html anywhere."""
    for path in [APP, *sorted((ROOT / "src").rglob("*.py"))]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                flagged = [k for k in node.keywords if k.arg == "unsafe_allow_html"
                           and not (isinstance(k.value, ast.Constant) and k.value.value is False)]
                if flagged:
                    assert path == APP, f"{path} uses unsafe_allow_html"
                    first = node.args[0] if node.args else None
                    fixed_name = isinstance(first, ast.Name) and first.id == "STYLE_BLOCK"
                    fixed_call = (isinstance(first, ast.Call) and isinstance(first.func, ast.Name)
                                  and first.func.id == "progress_html")
                    assert fixed_name or fixed_call, f"{path}:{node.lineno} passes something other than fixed markup"
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
                assert name not in {"html", "iframe"} or not str(ast.dump(func)).startswith("Attribute(value=Name(id='st'"), (
                    f"{path}:{node.lineno} uses st.{name}"
                )
            if isinstance(node, ast.Attribute) and node.attr in {"unsafe_allow_javascript", "unsafe_allow_jscode"}:
                pytest.fail(f"{path}:{node.lineno} enables JavaScript")


def load_progress_html():
    """`progress_html` from the app file, without running the app."""
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    wanted = {"PROGRESS_HTML", "SKELETON_HTML", "progress_html"}
    body = [n for n in tree.body
            if (isinstance(n, ast.Assign) and any(getattr(x, "id", "") in wanted for x in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name in wanted)]
    namespace: dict = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(APP), "exec"), namespace)  # our own constants
    return namespace["progress_html"]


def test_the_stylesheet_loads_nothing_from_outside():
    css = CSS.read_text(encoding="utf-8")
    assert "</style" not in css.lower() and "<script" not in css.lower()
    assert "@import" not in css and "url(" not in css.lower()


@pytest.mark.parametrize("ai", [True, False])
def test_progress_markup_is_fixed_text_in_a_few_plain_tags(ai):  # P4-12, P4-16
    html = load_progress_html()(ai, 25)
    assert {tag.lower() for tag in re.findall(r"<\s*/?\s*([a-zA-Z0-9]+)", html)} <= {"div", "span", "strong", "br"}
    assert not re.search(r"\bon\w+\s*=|javascript:|<script|<style|<img|<a\b|href|src\s*=", html, re.I)
    assert "{" not in html and "}" not in html  # every placeholder was filled
    assert ("rank 25 restaurants" in html) is ai


def test_progress_markup_only_accepts_a_whole_number():  # P4-12
    progress_html = load_progress_html()
    for hostile in ("<img src=x onerror=alert(1)>", "25; drop", None):
        with pytest.raises((ValueError, TypeError)):
            progress_html(True, hostile)


# --- Nothing found -----------------------------------------------------------------------------------------------


def test_no_matches_says_what_was_tried_and_what_to_try(harness):  # P2-29
    # Italian is only served in Indiranagar at a high price, so a low-budget Koramangala search finds nothing.
    rows = [*italian(2, cost=900), *STANDARD[9:]]
    at = harness(rows=rows).start()
    search(at, pref_location="Koramangala 5th Block", pref_cuisines=["Italian"], pref_budget="low")
    assert cards(at) == []
    assert any("No Italian restaurants" in s.value for s in at.subheader)
    text = page(at)
    assert "Already tried" in text and "Minimum rating lowered" in text
    assert "Try another cuisine" in text  # a suggestion without an action is shown as a hint, not a button
    assert not re.search(r"\bNone\b|\bnan\b", text)


def test_the_anywhere_button_applies_the_suggestion_and_searches_again(harness):
    # One Italian place in Whitefield only. A Koramangala search finds none, "Anywhere" finds it.
    rows = [rest("Lone Trattoria", "Whitefield", cuisines=["Italian"], rating=4.5, votes=300),
            *STANDARD[9:]]
    at = harness(rows=rows).start()
    search(at, pref_location="Koramangala 5th Block", pref_cuisines=["Italian"], pref_min_rating=0.0)
    assert cards(at) == []
    button = next((b for b in at.button if b.label.startswith("Choose") and "Anywhere" in b.label), None)
    assert button is not None, page(at)
    button.click()
    at.run()
    assert not at.exception, at.exception
    assert at.selectbox(key="pref_location").value == ANYWHERE
    assert [c.split("] ", 1)[1] for c in cards(at)] == ["Lone Trattoria"]


@pytest.mark.parametrize(
    ("status", "heading"),
    [
        ("city_not_covered", "Only Bangalore is covered"),
        ("unknown_location", 'Location "Nowhere" not found'),
        ("unknown_cuisine", 'Cuisine "Klingon" not found'),
    ],
)
def test_early_exits_show_a_friendly_empty_state(harness, monkeypatch, status, heading):
    message = {
        "city_not_covered": 'Only Bangalore is covered. "Mumbai" is outside the dataset.',
        "unknown_location": 'Location "Nowhere" not found in Bangalore. Did you mean Whitefield?',
        "unknown_cuisine": 'Cuisine "Klingon" not found in the dataset.',
    }[status]
    suggestions = [ANYWHERE] if status == "city_not_covered" else ["Whitefield"]
    response = RecommendationResponse(status=status, message=message, suggestions=suggestions)
    monkeypatch.setattr("recommender.service.recommend", lambda prefs, **kw: response)
    at = harness().start()
    search(at, pref_location="Indiranagar")
    text = page(at)
    assert heading.replace('"', '"') in text.replace("\\", "")
    assert cards(at) == []
    if status == "city_not_covered":
        assert "Search anywhere in Bangalore" in [b.label for b in at.button]


# --- Errors ---------------------------------------------------------------------------------------------------------------


def test_an_unexpected_error_shows_a_friendly_message_and_logs_details(harness, monkeypatch, caplog):  # P4-15
    def boom(prefs, **kw):
        raise RuntimeError(f"secret detail C:\\Users\\someone\\.env {KEY}")

    monkeypatch.setattr("recommender.service.recommend", boom)
    at = harness().start()
    with caplog.at_level(logging.ERROR, logger="recommender.app"):
        search(at, pref_location="Indiranagar")
    shown = " ".join(e.value for e in at.error)
    assert "Something went wrong while finding restaurants" in shown
    assert "secret detail" not in page(at) and KEY not in page(at)
    assert "secret detail" in caplog.text  # the details go to the log only
    assert at.exception == []


def test_missing_data_stops_with_a_friendly_message(harness, monkeypatch):  # P4-15
    def missing(*a, **k):
        raise DataUnavailableError(r"C:\private\path\restaurants.parquet is missing")

    h = harness()
    monkeypatch.setattr("recommender.data.load_dataset", missing)
    at = h.new().run()
    assert not at.exception
    shown = " ".join(e.value for e in at.error)
    assert "not ready" in shown
    assert "scripts/build_dataset.py" in shown  # P6-02: a fresh clone is told what to run
    assert "private" not in shown
    assert at.button == []  # no form is offered


def test_a_broken_configuration_stops_with_a_friendly_message(harness, monkeypatch):  # P4-15
    from recommender.config import ConfigError

    def bad(*a, **k):
        raise ConfigError(["RESULTS_N must be a whole number, got 'x'"])

    h = harness()
    monkeypatch.setattr("recommender.config.load_settings", bad)
    at = h.new().run()
    assert not at.exception
    assert "not ready" in " ".join(e.value for e in at.error)
    assert "RESULTS_N" not in page(at)


def test_a_required_key_that_is_missing_stops_the_app_with_a_clear_message(harness, monkeypatch, caplog):  # P6-04
    h = harness(keyed=False)
    strict = replace(SETTINGS, groq_api_key=None, require_groq_key=True)
    monkeypatch.setattr("recommender.config.load_settings", lambda *a, **k: strict)
    with caplog.at_level(logging.ERROR, logger="recommender.app"):
        at = h.new().run()
    assert not at.exception
    shown = " ".join(e.value for e in at.error)
    assert "not ready" in shown and "GROQ_API_KEY" in shown
    assert at.button == []  # no form is offered, so nobody searches without AI by accident
    assert "REQUIRE_GROQ_API_KEY" in caplog.text  # the operator's log names the setting


def test_a_required_key_that_is_present_lets_the_app_start(harness, monkeypatch):  # P6-04
    h = harness(ranker=FakeRanker(reply(IDS[:5])))
    strict = replace(SETTINGS, groq_api_key=KEY, require_groq_key=True)
    monkeypatch.setattr("recommender.config.load_settings", lambda *a, **k: strict)
    at = h.start()
    assert FIND in [b.label for b in at.button]
    assert at.error == []


def test_without_a_key_the_first_page_already_says_there_is_no_ai(harness, caplog):  # Phase 6, P0-01
    with caplog.at_level(logging.WARNING, logger="recommender.app"):
        at = harness(keyed=False).start()
    notes = " ".join(i.value for i in at.info)
    assert "AI ranking is not set up" in notes
    assert FIND in [b.label for b in at.button]  # the app still works
    assert "GROQ_API_KEY is not set" in caplog.text  # and the server log says so once, for the operator
    assert KEY not in page(at)


def test_the_apps_server_log_scrubs_key_shaped_text(harness):  # P6-04
    from recommender.config import RedactingFilter

    harness(ranker=FakeRanker()).start()
    handlers = logging.getLogger("recommender").handlers
    assert handlers and all(any(isinstance(f, RedactingFilter) for f in h.filters) for h in handlers)


def test_with_a_key_the_first_page_has_no_such_notice(harness, caplog):
    with caplog.at_level(logging.WARNING, logger="recommender.app"):
        at = harness(ranker=FakeRanker()).start()
    assert "AI ranking is not set up" not in " ".join(i.value for i in at.info)
    assert "GROQ_API_KEY is not set" not in caplog.text


def test_streamlit_error_details_are_off():  # P4-15
    import tomllib

    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["client"]["showErrorDetails"] == "none"  # `false` is deprecated and means "stacktrace"
    assert config["browser"]["gatherUsageStats"] is False


# --- The stylesheet matches the app ---------------------------------------------------------------------------------


def test_every_container_key_has_a_style_rule():
    css = CSS.read_text(encoding="utf-8")
    keys = set(re.findall(r'st\.container\(key="([a-z_]+)"', APP.read_text(encoding="utf-8")))
    keys |= {"card_"}  # f"card_{rank}"
    assert keys >= {"topbar", "prefs_panel", "results_head", "summary_card", "empty_state",
                    "empty_icon", "footer", "card_"}
    missing = [k for k in sorted(keys) if f"st-key-{k}" not in css]
    assert missing == [], f"no CSS for container keys: {missing}"
    for cls in ("st-progress", "st-spinner", "sk-card"):  # classes used by the fixed markup
        assert f".{cls}" in css, cls
