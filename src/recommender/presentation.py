"""What the UI shows, as plain text: labels, notices and safe text. No Streamlit import.

Keeping this out of the app makes it testable (edge cases P4-06, P4-07, P4-09, P4-12, P4-18)
and keeps every rule about wording in one place.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from .data import Dataset
from .models import (
    ANYWHERE,
    BUDGETS,
    FallbackReason,
    Preferences,
    RecommendationResponse,
    Restaurant,
    budget_range,
)

# --- Safe text (P4-12) ------------------------------------------------------------------

_ASCII_PUNCTUATION = re.compile(r"([!-/:-@\[-`{-~])")
_ZERO_WIDTH_SPACE = "\u200b"
_SCHEME = re.compile(r"(?i)(https?://)")
_WWW = re.compile(r"(?i)\b(www)(?=\.)")


def md_escape(text: object) -> str:
    """Make text show literally in Streamlit's Markdown.

    Model output and dataset text (names, explanations) must display as plain text: no
    emphasis, headings, lists, links, math (`$`), colour directives (`:red[...]`) or HTML.
    Every ASCII punctuation character gets a backslash, which CommonMark defines as "this
    character, literally". Whitespace is collapsed, so text cannot start a new block.

    Backslashes do not stop automatic links: Streamlit turns `http://...`, `www....` and
    e-mail addresses into links after the escapes are removed (seen in the browser). So an
    invisible zero-width space is added where such a link would start: after `http(s)://`,
    before the dot of `www.`, and after `@`. The text looks the same, but it is no longer a
    link, so a model cannot put a clickable link on the page.
    """
    text = " ".join(str(text).split())
    text = _SCHEME.sub(r"\1" + _ZERO_WIDTH_SPACE, text)
    text = _WWW.sub(r"\1" + _ZERO_WIDTH_SPACE, text)
    text = text.replace("@", "@" + _ZERO_WIDTH_SPACE)
    return _ASCII_PUNCTUATION.sub(r"\\\1", text)


# --- Inputs -------------------------------------------------------------------------------


def location_options(dataset: Dataset) -> list[str]:
    """"Anywhere in Bangalore" first, then every locality and area once (P4-06)."""
    seen = {ANYWHERE.casefold()}
    options = [ANYWHERE]
    for name in dataset.localities():
        if name.casefold() not in seen:
            seen.add(name.casefold())
            options.append(name)
    return options


def budget_options(low_max: int, medium_max: int) -> dict[str, str]:
    """Radio labels that show the rupee range of each band, from the settings (P4-07)."""
    return {band: f"{band.capitalize()} · {budget_range(band, low_max, medium_max)}" for band in BUDGETS}


def summary_line(prefs: Preferences) -> str:
    """"Koramangala · Medium · Italian · 4.0+ ★": what the results are for."""
    cuisines = ", ".join(prefs.cuisines) if prefs.cuisines else "Any cuisine"
    return f"{prefs.location} · {prefs.budget.capitalize()} · {cuisines} · {prefs.min_rating:.1f}+ ★"


# --- One restaurant card (P4-09, P4-18) ---------------------------------------------------


def votes_label(votes: int) -> str:
    if votes <= 0:
        return "No votes yet"
    return f"{votes:,} vote" + ("" if votes == 1 else "s")


def rating_label(r: Restaurant) -> str:
    """The rating as text, so it does not rest on a star icon alone (P4-18)."""
    if r.rating is None:
        return "New: not yet rated" if r.is_new else "Not rated"
    return f"{r.rating:.1f} out of 5 · {votes_label(r.votes)}"


def cost_label(r: Restaurant) -> str:
    return f"₹{r.cost_for_two:,} for two" if r.cost_for_two else "Cost not listed"


def band_label(r: Restaurant) -> str | None:
    return r.budget_band.capitalize() if r.budget_band else None


def tag_labels(r: Restaurant) -> list[str]:
    """Cuisines, then the restaurant type, each word once (the data lists "Cafe" under both)."""
    seen: set[str] = set()
    tags = []
    for tag in [*r.cuisines[:6], *r.rest_type[:2]]:
        if tag.casefold() not in seen:
            seen.add(tag.casefold())
            tags.append(tag)
    return tags


def place_label(r: Restaurant) -> str:
    """The locality, which tells apart two branches with the same name (P4-10)."""
    return r.location or (r.areas[0] if r.areas else "Location not listed")


def is_inferred(match: str) -> bool:
    """A matched preference that the model says it guessed (shown differently from a fact)."""
    return "inferred" in match.casefold()


# --- Notices --------------------------------------------------------------------------------

FALLBACK_HEADLINE = "AI explanations are unavailable right now, so these are ranked by rating."

_FALLBACK_DETAIL: dict[str, str] = {
    "ai_disabled": "The AI ranking is switched off.",
    "not_configured": "The AI service is not set up on this server (no API key).",
    "rate_limit": "The AI service is busy. Try again in a minute for AI explanations.",
    "timeout": "The AI service took too long to answer. Try again in a moment.",
    "connection": "The AI service could not be reached. Try again in a moment.",
    "server_error": "The AI service had a problem. Try again in a moment.",
    "api_error": "The AI service had a problem. Try again in a moment.",
    "truncated": "The AI's answer could not be used. Try again in a moment.",
    "empty": "The AI's answer could not be used. Try again in a moment.",
    "invalid_output": "The AI's answer could not be used. Try again in a moment.",
    "too_few_picks": "The AI's answer could not be used. Try again in a moment.",
    # Problems only the owner can fix. Nothing about the cause is shown to users (P4-15).
    "auth": "The AI service is not available at the moment.",
    "bad_request": "The AI service is not available at the moment.",
    "request_too_large": "The AI service is not available at the moment.",
    "unexpected": "The AI service is not available at the moment.",
}


def fallback_notice(reason: FallbackReason | None) -> tuple[str, str]:
    """(headline, detail) for results that came from the rule-based ranking (P4-14)."""
    return FALLBACK_HEADLINE, _FALLBACK_DETAIL.get(reason or "", "Try again in a moment.")


SourceKind = Literal["ai", "fallback"]


def source_badge(response: RecommendationResponse) -> tuple[SourceKind, str]:
    if response.source == "ai":
        return "ai", "AI-ranked" + (" · saved result" if response.from_cache else "")
    return "fallback", "Ranked by rating"


def few_results_note(shown: int, wanted: int) -> str | None:
    """"Only 3 restaurants matched." when fewer than asked for exist. Never padded (P4-08)."""
    if 0 < shown < wanted:
        return f"Only {shown} restaurant{'s' if shown != 1 else ''} matched."
    return None


# --- No matches: what the user can do next ------------------------------------------------------

Action = Literal["anywhere", "unrated"]


@dataclass(frozen=True)
class Suggestion:
    text: str
    action: Action | None  # set when one click can apply the suggestion


def suggestions_with_actions(suggestions: list[str]) -> list[Suggestion]:
    """The service's suggestions, each marked with the click that applies it, if any.

    The service only offers these when they would return results (filtering.no_match_suggestions),
    so they are shown as they are, not replaced by generic advice.
    """
    result = []
    for text in suggestions:
        action: Action | None = None
        if text.startswith(f'Choose "{ANYWHERE}"'):
            action = "anywhere"
        elif text.startswith("Include unrated"):
            action = "unrated"
        result.append(Suggestion(text, action))
    return result
