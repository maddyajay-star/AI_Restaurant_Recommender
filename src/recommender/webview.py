"""What the web page shows, as plain data: the same wording and rules as the Streamlit app.

Everything here is text for `textContent`, never HTML: names, cuisines and explanations come from the
dataset or the model, and the page must not interpret them. No FastAPI import, so it is easy to test.
"""

from __future__ import annotations

from typing import Any

from . import presentation as pres
from .config import Settings
from .data import Dataset
from .models import EXTRA_LABELS, FREE_TEXT_MAX_CHARS, Preferences, Recommendation, RecommendationResponse

LIMIT_NOTICE = (
    "You have used your AI searches for this hour.",
    "These results are ranked by rating and number of votes. AI explanations are back in a while.",
)
AI_OFF_NOTICE = ("AI explanations are switched off.", "These results are ranked by rating and number of votes.")


def options_view(dataset: Dataset, settings: Settings) -> dict[str, Any]:
    """The choices the form offers, from the data and the settings (never copied into the page)."""
    budgets = pres.budget_options(settings.budget_low_max, settings.budget_medium_max)
    return {
        "locations": pres.location_options(dataset),
        "budgets": [{"value": value, "label": label} for value, label in budgets.items()],
        "cuisines": dataset.cuisines(),
        "extras": [{"value": value, "label": label.capitalize()} for value, label in EXTRA_LABELS.items()],
        "defaults": {"location": pres.ANYWHERE, "budget": "medium", "min_rating": 3.5},
        "free_text_max": FREE_TEXT_MAX_CHARS,
    }


def pick_view(pick: Recommendation) -> dict[str, Any]:
    r = pick.restaurant
    band = pres.band_label(r)
    matches = pick.matched_preferences[:8]
    return {
        "rank": pick.rank,
        "name": r.name,
        "place": pres.place_label(r),
        "rating": pres.rating_label(r),
        "cost": pres.cost_label(r) + (f" ({band.lower()} budget)" if band else ""),
        "tags": pres.tag_labels(r),
        "explanation": pick.explanation,
        "matches": [m for m in matches if not pres.is_inferred(m)],  # confirmed by the data
        "guesses": [m for m in matches if pres.is_inferred(m)],  # the model says it guessed
        "caveats": list(pick.caveats),
    }


def response_view(
    response: RecommendationResponse, prefs: Preferences, settings: Settings, *, notice: tuple[str, str] | None = None
) -> dict[str, Any]:
    """One search outcome. `notice` replaces the usual fallback wording (a limit, or AI switched off)."""
    if response.status == "city_not_covered":  # the page's own wording, as in the Streamlit app
        return {
            "status": response.status,
            "title": "Only Bangalore is covered",
            "message": response.message,
            "suggestions": [{"text": "Search anywhere in Bangalore", "action": "anywhere"}],
            "relaxations": [],
        }
    if response.status != "ok":
        return {
            "status": response.status,
            "title": None,
            "message": response.message,
            "suggestions": [{"text": s.text, "action": s.action} for s in pres.suggestions_with_actions(response.suggestions)],
            "relaxations": [r.message for r in response.relaxations],
        }
    kind, label = pres.source_badge(response)
    if kind == "fallback" and notice is None:
        notice = pres.fallback_notice(response.fallback_reason)
    shown = len(response.picks)
    return {
        "status": "ok",
        "source": kind,
        "source_label": label,
        "heading": f"Showing {shown} restaurant{'s' if shown != 1 else ''} for {pres.summary_line(prefs)}",
        "notice": {"headline": notice[0], "detail": notice[1]} if kind == "fallback" and notice else None,
        "relaxations": [r.message for r in response.relaxations],
        "few_results_note": pres.few_results_note(shown, settings.results_n),
        "summary": response.summary if kind == "ai" else "",
        "picks": [pick_view(p) for p in response.picks],
    }
