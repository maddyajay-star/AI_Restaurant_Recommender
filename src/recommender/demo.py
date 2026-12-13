"""The four demo scenarios (Phase 6; docs/demo.md is the talk track, scripts/demo.py runs them).

Each one shows a different part of the product on the real dataset:
1. a normal search,  2. a search that has to be relaxed,  3. a pick driven by an extra,
4. the app when the AI is unavailable (a simulated outage, so the demo never depends on quota).
Steps 1 to 3 use the AI when a key is set and fall back on their own if it fails, which is the
same behaviour the fourth step shows on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass

from .llm import LLMFailure, LLMReply
from .models import Preferences


@dataclass(frozen=True)
class DemoStep:
    key: str
    title: str
    point: str  # what to show the audience
    prefs: Preferences
    outage: str | None = None  # simulate this AI failure (a FallbackReason) instead of calling the AI


class OutageRanker:
    """A ranker that always fails, as the AI service does during an outage or when credit runs out."""

    def __init__(self, reason: str = "rate_limit"):
        self.reason = reason
        self.calls = 0

    def rank(self, system: str, user: str, *, transport_retries: int | None = None) -> LLMReply:
        self.calls += 1
        raise LLMFailure(self.reason, "simulated outage for the demo")  # type: ignore[arg-type]


DEMO_STEPS: tuple[DemoStep, ...] = (
    DemoStep(
        key="normal",
        title="1. A normal search",
        point=(
            "Five picks in the model's order, each with a reason that uses the numbers in the data "
            "(rating, votes, price) and green chips for the preferences it matches."
        ),
        prefs=Preferences(location="Koramangala 5th Block", budget="medium", cuisines=["Italian"], min_rating=4.0),
    ),
    DemoStep(
        key="relaxed",
        title="2. Too strict, so the search is widened",
        point=(
            "Few Italian places in Koramangala 5th Block are both cheap and rated 4.5 or more. The app lowers the "
            "rating and widens the budget, says so in a banner, and marks each pick that misses an original limit."
        ),
        prefs=Preferences(location="Koramangala 5th Block", budget="low", cuisines=["Italian"], min_rating=4.5),
    ),
    DemoStep(
        key="extras",
        title="3. An extra decides the pick",
        point=(
            "'Quick service' is not a column in the data, so the app infers it from the restaurant type (Quick Bites) "
            "and labels it as inferred (grey chip), not as a confirmed fact. The wish in the text box is treated as a wish."
        ),
        prefs=Preferences(
            location="Anywhere in Bangalore",
            budget="low",
            cuisines=["South Indian"],
            min_rating=4.0,
            extras=["quick_service"],
            free_text="a quick breakfast before work",
        ),
    ),
    DemoStep(
        key="fallback",
        title="4. The AI is unavailable",
        point=(
            "Same kind of search, but the AI service answers 'rate limit' (what happens when the free allowance or the "
            "credit runs out). The app still returns five picks, ranked by rating, with a plain note and no error page. "
            "Wishes that only the AI could weigh ('anniversary dinner') are ignored; the table-booking extra still counts."
        ),
        prefs=Preferences(
            location="Indiranagar",
            budget="high",
            cuisines=["Continental"],
            min_rating=4.0,
            extras=["table_booking"],
            free_text="anniversary dinner",
        ),
        outage="rate_limit",
    ),
)


def step_by_key(key: str) -> DemoStep:
    for step in DEMO_STEPS:
        if step.key == key:
            return step
    raise KeyError(key)
