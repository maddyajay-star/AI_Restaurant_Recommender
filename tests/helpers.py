"""Shared test helpers: small hand-made datasets and settings. No network."""

from __future__ import annotations

import pandas as pd

from recommender.config import load_settings
from recommender.data import PROCESSED_COLUMNS, Dataset, budget_band, normalize_key
from recommender.llm import LLMReply, RankedPick, RecommendationResult
from recommender.models import Preferences
from recommender.service import recommend

SETTINGS = load_settings({})  # defaults: K=25, N=5, m=50, bands 300/700


# --- Helpers -----------------------------------------------------------------------


def rest(name: str, location: str = "Indiranagar", **kw) -> dict:
    """One processed-dataset row with sensible defaults."""
    row = {
        "name": name,
        "location": location,
        "areas": kw.pop("areas", [location]),
        "cuisines": kw.pop("cuisines", ["North Indian"]),
        "cost": kw.pop("cost", 500),
        "rating": kw.pop("rating", 4.0),
        "votes": kw.pop("votes", 100),
        "tags": kw.pop("tags", []),
        "rest_type": kw.pop("rest_type", ["Casual Dining"]),
        "address": kw.pop("address", None),
    }
    row["is_new"] = kw.pop("is_new", row["rating"] is None)
    assert not kw, kw
    return row


def make_frame(rows: list[dict]) -> pd.DataFrame:
    records = []
    for i, r in enumerate(rows):
        records.append(
            {
                "restaurant_id": f"r_{i:04d}",
                "name": r["name"],
                "name_key": normalize_key(r["name"]),
                "address": r["address"] or f"{i}, Test Road, Bangalore",
                "location": r["location"],
                "listed_in_city": list(r["areas"]),
                "listed_in_type": [],
                "cuisines": list(r["cuisines"]),
                "cuisines_lower": [c.casefold() for c in r["cuisines"]],
                "cost_for_two": r["cost"],
                "budget_band": budget_band(r["cost"], 300, 700),
                "rating": r["rating"],
                "is_new": r["is_new"],
                "votes": r["votes"],
                "rest_type": list(r["rest_type"]),
                "dish_liked": [],
                "online_order": None,
                "book_table": None,
                "tags": list(r["tags"]),
                "review_snippets": [],
            }
        )
    df = pd.DataFrame(records, columns=list(PROCESSED_COLUMNS))
    df["cost_for_two"] = pd.array(df["cost_for_two"], dtype="Int64")
    df["rating"] = pd.array(df["rating"], dtype="Float64")
    df["online_order"] = pd.array(df["online_order"], dtype="boolean")
    df["book_table"] = pd.array(df["book_table"], dtype="boolean")
    return df


def dataset(rows: list[dict]) -> Dataset:
    return Dataset.from_frame(make_frame(rows))


def prefs(**kw) -> Preferences:
    kw.setdefault("location", "Indiranagar")
    kw.setdefault("budget", "medium")
    kw.setdefault("min_rating", 0.0)
    return Preferences(**kw)


def run(rows_or_ds, **kw):
    ds = rows_or_ds if isinstance(rows_or_ds, Dataset) else dataset(rows_or_ds)
    return recommend(prefs(**kw), dataset=ds, settings=SETTINGS)


def names(response) -> list[str]:
    return [p.restaurant.name for p in response.picks]


def many(n: int, prefix: str = "Place", **kw) -> list[dict]:
    return [rest(f"{prefix} {i:02d}", **kw) for i in range(n)]


# Rated restaurants elsewhere, so the dataset mean C is realistic (about 3.6, as in the real data).
FILLER = many(20, "Filler", location="Whitefield", rating=3.5, cuisines=["Chinese"])


# --- A scripted stand-in for the Groq ranker ---------------------------------------------


def reply(
    ids, *, summary="A fine shortlist.", prompt=4000, out=3000, reasoning=2400, model="openai/gpt-oss-120b",
    explanation=None, matched=("medium budget",),
):
    """A valid LLMReply that ranks `ids` in order. `explanation` may use {id}."""
    picks = [
        RankedPick(
            restaurant_id=i,
            rank=n,
            explanation=(explanation or "{id} suits you.").format(id=i),
            matched_preferences=list(matched),
        )
        for n, i in enumerate(ids, 1)
    ]
    return LLMReply(
        result=RecommendationResult(summary=summary, picks=picks),
        model=model, prompt_tokens=prompt, completion_tokens=out, reasoning_tokens=reasoning, latency_seconds=6.0,
    )


class FakeRanker:
    """Plays back scripted steps: an LLMReply to return, or an exception to raise."""

    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls: list[dict] = []

    def rank(self, system, user, *, transport_retries=None):
        self.calls.append({"system": system, "user": user, "transport_retries": transport_retries})
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        return step
