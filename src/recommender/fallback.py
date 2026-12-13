"""Deterministic ranking with template explanations (Architecture.md section 7).

Used for every request until the LLM arrives in Phase 3, and after that whenever
the LLM call fails. The summary template is reused when validation drops an AI pick.
"""

from __future__ import annotations

from typing import Literal

from .data import normalize_key
from .filtering import CuisineMatch, LocationMatch, _join
from .models import (
    EXTRA_LABELS,
    EXTRA_TO_TAG,
    INFERRED_TAGS,
    Candidate,
    Preferences,
    Recommendation,
    Restaurant,
)

MAX_CUISINES_SHOWN = 3  # then "and 4 more" (P2-40)


def pick_top(candidates: list[Candidate], n: int) -> list[Candidate]:
    """Top N in candidate order, with at most one branch of each chain unless there
    aren't enough other candidates (P2-33)."""
    picks, seen, rest = [], set(), []
    for candidate in candidates:
        key = normalize_key(candidate.restaurant.name)  # same key as name_key
        if key in seen:
            rest.append(candidate)
            continue
        seen.add(key)
        picks.append(candidate)
        if len(picks) == n:
            return picks
    picks += rest[: n - len(picks)]
    order = {id(c): i for i, c in enumerate(candidates)}
    return sorted(picks, key=lambda c: order[id(c)])


def rating_text(restaurant: Restaurant) -> str:
    if restaurant.rating is None:
        return "New, not yet rated" if restaurant.is_new else "Rating not available"
    votes = f"{restaurant.votes:,} vote{'s' if restaurant.votes != 1 else ''}"
    return f"Rated {restaurant.rating:.1f} from {votes}"


def cuisine_text(restaurant: Restaurant, wanted: CuisineMatch) -> str:
    if not restaurant.cuisines:
        return "cuisine not listed"
    wanted_keys = wanted.keys
    first = [c for c in restaurant.cuisines if c.casefold() in wanted_keys]
    ordered = first + [c for c in restaurant.cuisines if c not in first]
    shown, hidden = ordered[:MAX_CUISINES_SHOWN], len(ordered) - MAX_CUISINES_SHOWN
    if hidden > 0:
        return f"serves {', '.join(shown)} and {hidden} more"
    return f"serves {_join(shown)}"


def cost_text(restaurant: Restaurant) -> str:
    if restaurant.cost_for_two is None:
        return "Cost not listed"
    return f"₹{restaurant.cost_for_two:,} for two"


def extras_text(candidate: Candidate) -> str | None:
    labels = []
    for extra in candidate.matched_extras:
        label = EXTRA_LABELS[extra]
        if EXTRA_TO_TAG[extra] in INFERRED_TAGS:
            label += " (inferred from restaurant type)"
        labels.append(label)
    return _join(labels) if labels else None


def explain(candidate: Candidate, cuisine: CuisineMatch) -> str:
    """"Rated 4.3 from 1,200 votes; serves North Indian; ₹600 for two." (section 7)"""
    r = candidate.restaurant
    parts = [rating_text(r), cuisine_text(r, cuisine), cost_text(r)]
    if (extras := extras_text(candidate)) is not None:
        parts.append(extras)
    return "; ".join(parts) + "."


def matched_preferences(candidate: Candidate, prefs: Preferences, location: LocationMatch, cuisine: CuisineMatch) -> list[str]:
    """The user's preferences this restaurant meets, judged against the original limits."""
    r = candidate.restaurant
    missed = set(candidate.missed_limits)
    matched = []
    if "budget" not in missed:
        matched.append(f"{prefs.budget} budget")
    if cuisine.names and not cuisine.filter_all:
        matched += [c for c in r.cuisines if c.casefold() in cuisine.keys]
    if r.rating is not None and prefs.min_rating > 0 and "rating" not in missed:
        matched.append(f"rated {prefs.min_rating:.1f}+")
    if location.kind != "anywhere" and "location" not in missed:
        matched.append(str(location.name))
    for extra in candidate.matched_extras:
        label = EXTRA_LABELS[extra]
        matched.append(label + (" (inferred)" if EXTRA_TO_TAG[extra] in INFERRED_TAGS else ""))
    return matched


def template_summary(
    picks: list[Recommendation],
    location: LocationMatch,
    cuisine: CuisineMatch,
    prefs: Preferences,
    ranked_by: Literal["rating", "ai"] = "rating",
) -> str:
    """A summary built from the picks that are actually shown. `ranked_by="ai"` is used when
    validation dropped a pick and the AI's own summary can no longer be trusted (P3-13)."""
    if not picks:
        return ""
    what = f"{cuisine.label()} " if cuisine.label() else ""
    names = _join([p.restaurant.name for p in picks[:3]])
    if len(picks) == 1:
        return f"One pick for {what}food {location.label()} on a {prefs.budget} budget: {names}."
    lead = "led by" if len(picks) > 3 else "namely"
    basis = ", ranked by rating weighted by number of votes" if ranked_by == "rating" else ""
    return f"{len(picks)} picks for {what}food {location.label()} on a {prefs.budget} budget{basis}, {lead} {names}."


def recommend_fallback(
    candidates: list[Candidate],
    prefs: Preferences,
    location: LocationMatch,
    cuisine: CuisineMatch,
    n: int,
) -> tuple[list[Recommendation], str]:
    """The top N candidates with template explanations, and a template summary."""
    picks = [
        Recommendation(
            rank=i,
            restaurant=c.restaurant,
            explanation=explain(c, cuisine),
            matched_preferences=matched_preferences(c, prefs, location, cuisine),
            caveats=list(c.caveats),
        )
        for i, c in enumerate(pick_top(candidates, n), start=1)
    ]
    return picks, template_summary(picks, location, cuisine, prefs)
