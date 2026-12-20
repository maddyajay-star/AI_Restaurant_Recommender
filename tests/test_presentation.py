"""What the UI shows, as text: edge cases P4-06, P4-07, P4-08, P4-09, P4-10, P4-12, P4-14, P4-18."""

from __future__ import annotations

import re
from typing import get_args

import pytest
from helpers import dataset, prefs, rest

from recommender import presentation as pres
from recommender.models import ANYWHERE, FallbackReason, RecommendationResponse, Restaurant


def restaurant(**kw) -> Restaurant:
    base = dict(
        id="r_0000000001", name="Onesta", address=None, location="Koramangala 4th Block", areas=["Koramangala 4th Block"],
        listing_types=[], cuisines=["Italian"], cost_for_two=600, budget_band="medium", rating=4.4, votes=9085,
        is_new=False, rest_type=["Casual Dining"], dish_liked=[], online_order=None, book_table=None, tags=[],
        review_snippets=[],
    )
    base.update(kw)
    return Restaurant(**base)


# --- Safe text (P4-12) -------------------------------------------------------------------------

HOSTILE = [
    "*bold* and _italic_ and `code`",
    "<script>alert(1)</script> <img src=x onerror=alert(1)>",
    "[click here](https://evil.example/login) https://evil.example www.evil.example mail@evil.example",
    "# heading\n- list item\n1. numbered\n> quote\n---",
    "$x^2$ and $$y$$",
    ":red[coloured] :green-badge[badge] :material/delete: :smile:",
    "| a | b |\n|---|---|",
    "&lt;b&gt; &amp; \\ backslash",
]


@pytest.mark.parametrize("text", HOSTILE)
def test_every_punctuation_mark_is_escaped(text):
    escaped = pres.md_escape(text)
    # Remove each backslash-and-character pair: nothing but letters, digits, spaces and
    # non-ASCII text may be left, so no character can act as Markdown.
    stripped = re.sub(r"\\[!-/:-@\[-`{-~]", "", escaped)
    assert not re.search(r"[!-/:-@\[-`{-~]", stripped), escaped
    assert "\n" not in escaped  # collapsed, so it cannot start a new block


def test_escaping_keeps_the_words_and_non_ascii_text():
    assert pres.md_escape("Café  Ünïque\t₹600\n★ 4.4") == "Café Ünïque ₹600 ★ 4\\.4"
    assert pres.md_escape("") == "" and pres.md_escape(None) == "None"


# What Streamlit's Markdown renderer links by itself once the backslashes are removed (GFM "autolink
# literals": http(s)://host, www.host and e-mail addresses). Found in the browser: escaping alone
# left http://evil.example clickable.
_AUTOLINKS = [
    re.compile(r"(?i)(https?://|www(?=\.))[-.\w]+"),
    re.compile(r"[-.\w+]+@[-\w]+(?:\.[-\w]+)+"),
]


def _as_rendered(text: str) -> str:
    """The text a renderer sees after it has processed the backslash escapes."""
    return re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", pres.md_escape(text))


@pytest.mark.parametrize(
    "text",
    [
        "https://evil.example/login",
        "HTTP://EVIL.EXAMPLE",
        "go to www.evil.example now",
        "WWW.Evil.Example",
        "mail@evil.example",
        "a.b+c@d-e.example.org",
        "(http://evil.example)",
        "see http://a.b, www.c.d and x@y.zz",
        "[click](http://evil.example/x)",
    ],
)
def test_no_link_or_address_is_left_for_the_renderer_to_make_clickable(text):  # P4-12
    shown = _as_rendered(text)
    for pattern in _AUTOLINKS:
        assert not pattern.search(shown), shown
    assert shown.replace("\u200b", "") == " ".join(text.split())  # a reader sees the same words


def test_ordinary_text_gets_no_invisible_characters():
    assert "\u200b" not in pres.md_escape("Rated 4.5 from 210 votes; serves Italian, Cafe and 2 more; ₹600 for two.")
    assert "\u200b" not in pres.md_escape("A website is not mentioned. Wwwork. Cafe - 12th Main")


def test_a_name_with_an_at_sign_still_reads_normally():
    assert _as_rendered("Cafe @ MG Road").replace("\u200b", "") == "Cafe @ MG Road"


def test_an_explanation_in_a_real_markdown_renderer_is_literal():
    """Check against an actual CommonMark parser if one is installed (markdown-it comes with
    Streamlit's dependencies in some versions); otherwise the property test above stands."""
    markdown_it = pytest.importorskip("markdown_it")
    html = markdown_it.MarkdownIt("commonmark").render(pres.md_escape(HOSTILE[1]))
    assert "<script" not in html and "<img" not in html


# --- Location and budget inputs (P4-06, P4-07) -----------------------------------------------------


def test_locations_start_with_anywhere_and_list_each_name_once():
    ds = dataset([
        rest("A", location="Indiranagar", areas=["Indiranagar", "Koramangala"]),
        rest("B", location="Koramangala", areas=["Koramangala"]),
        rest("C", location="indiranagar", areas=["indiranagar"]),  # same name, other case
    ])
    options = pres.location_options(ds)
    assert options[0] == ANYWHERE
    assert len(options) == len({o.casefold() for o in options})
    assert {o.casefold() for o in options} == {ANYWHERE.casefold(), "indiranagar", "koramangala"}


def test_anywhere_is_not_listed_twice_if_the_data_contains_it():
    ds = dataset([rest("A", location="Anywhere in Bangalore", areas=["Anywhere in Bangalore"])])
    assert pres.location_options(ds).count(ANYWHERE) == 1


def test_budget_labels_show_the_ranges_from_the_settings():
    assert pres.budget_options(300, 700) == {
        "low": "Low · up to ₹300", "medium": "Medium · ₹301–700", "high": "High · over ₹700",
    }
    assert pres.budget_options(400, 800)["high"] == "High · over ₹800"  # follows the config


def test_summary_line():
    p = prefs(location="Koramangala", budget="medium", cuisines=["Italian", "Thai"], min_rating=4.0)
    assert pres.summary_line(p) == "Koramangala · Medium · Italian, Thai · 4.0+ ★"
    assert pres.summary_line(prefs(location=ANYWHERE, min_rating=3.5)) == f"{ANYWHERE} · Medium · Any cuisine · 3.5+ ★"


# --- Card text (P4-09, P4-18) ----------------------------------------------------------------------


def test_rated_restaurant():
    r = restaurant()
    assert pres.rating_label(r) == "4.4 out of 5 · 9,085 votes"  # also written as text (P4-18)
    assert pres.cost_label(r) == "₹600 for two" and pres.band_label(r) == "Medium"
    assert pres.place_label(r) == "Koramangala 4th Block"


def test_new_unrated_restaurant():
    r = restaurant(rating=None, votes=0, is_new=True)
    assert pres.rating_label(r) == "New: not yet rated"
    assert pres.rating_label(restaurant(rating=None, is_new=False)) == "Not rated"


def test_missing_votes_and_cost_never_show_none_or_nan():
    r = restaurant(votes=0, cost_for_two=None, budget_band=None, location=None, areas=[])
    assert pres.rating_label(r) == "4.4 out of 5 · No votes yet"
    assert pres.cost_label(r) == "Cost not listed" and pres.band_label(r) is None
    assert pres.place_label(r) == "Location not listed"
    for text in (pres.rating_label(r), pres.cost_label(r), pres.place_label(r)):
        assert "None" not in text and "nan" not in text.lower()


def test_one_vote_and_zero_cost():
    assert pres.votes_label(1) == "1 vote" and pres.votes_label(2) == "2 votes"
    assert pres.cost_label(restaurant(cost_for_two=0)) == "Cost not listed"


def test_place_falls_back_to_the_first_area():
    assert pres.place_label(restaurant(location=None, areas=["HSR", "BTM"])) == "HSR"


def test_inferred_matches_are_recognised():
    assert pres.is_inferred("Family-friendly (inferred)") and pres.is_inferred("quick service, INFERRED")
    assert not pres.is_inferred("Medium budget")


# --- Notices (P4-08, P4-14, P4-15) -----------------------------------------------------------------


def test_every_fallback_reason_has_a_notice_without_internals():
    reasons = get_args(FallbackReason)
    assert len(reasons) >= 15
    for reason in reasons:
        headline, detail = pres.fallback_notice(reason)
        assert headline == "AI explanations are unavailable right now, so these are ranked by rating."
        assert detail and detail.endswith(".")
        for leak in ("gsk_", "api key", "401", "429", "groq", "token", "traceback"):
            assert leak not in detail.lower() or reason == "not_configured", (reason, detail)


def test_rate_limit_notice_tells_the_user_to_wait():
    assert pres.fallback_notice("rate_limit")[1] == "The AI service is busy. Try again in a minute for AI explanations."


def test_unknown_reason_still_gets_a_notice():
    assert pres.fallback_notice(None)[1] and pres.fallback_notice("something_new")[1]  # type: ignore[arg-type]


def test_source_badge():
    assert pres.source_badge(RecommendationResponse(status="ok", source="ai")) == ("ai", "AI-ranked")
    cached = RecommendationResponse(status="ok", source="ai", from_cache=True)
    assert pres.source_badge(cached) == ("ai", "AI-ranked · saved result")
    assert pres.source_badge(RecommendationResponse(status="ok", source="fallback")) == ("fallback", "Ranked by rating")


@pytest.mark.parametrize(
    "shown, wanted, note",
    [(3, 5, "Only 3 restaurants matched."), (1, 5, "Only 1 restaurant matched."), (5, 5, None), (0, 5, None)],
)
def test_few_results_note(shown, wanted, note):
    assert pres.few_results_note(shown, wanted) == note


# --- No matches -------------------------------------------------------------------------------------


def test_suggestions_are_kept_and_the_actionable_ones_marked():
    got = pres.suggestions_with_actions([
        "Try another cuisine. Most common in Indiranagar: Cafe, Chinese",
        'Choose "Anywhere in Bangalore": 14 matches across the city',
        "Include unrated restaurants: 3 new places match",
        "Try a lower minimum rating, a higher budget or another area",
    ])
    assert [s.action for s in got] == [None, "anywhere", "unrated", None]
    assert got[1].text.startswith('Choose "Anywhere in Bangalore"')  # the service's own wording is shown


def test_tags_list_each_word_once_cuisines_first():
    r = restaurant(cuisines=["Bakery", "Cafe", "Italian"], rest_type=["Cafe", "Casual Dining", "Bakery"])
    assert pres.tag_labels(r) == ["Bakery", "Cafe", "Italian", "Casual Dining"]
