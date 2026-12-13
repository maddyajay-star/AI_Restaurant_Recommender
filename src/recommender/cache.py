"""In-memory result cache: Architecture.md section 5.4, edge cases P3-27 to P3-30.

Only successful AI results are cached. A fallback result is never stored, otherwise one
brief API outage would keep serving fallback results after the API recovers (P3-28).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Hashable

from .config import Settings
from .data import match_key
from .models import Preferences, RecommendationResponse


def make_cache_key(
    prefs: Preferences,
    location_name: str,
    *,
    dataset_version: str,
    prompt_version: str,
    settings: Settings,
) -> tuple[Hashable, ...]:
    """Everything that can change the answer, normalized so equivalent requests share a key.

    Preferences are normalized (cuisines sorted, case and spacing ignored, P3-27). The rest
    is the dataset version, prompt version, model and reasoning effort, plus the settings
    that change which candidates are sent or how they are shown, so a change to any of them
    never serves an old result (P3-29).
    """
    return (
        match_key(location_name),
        prefs.budget,
        tuple(sorted(match_key(c) for c in prefs.cuisines)),
        prefs.min_rating,
        prefs.include_unrated,
        tuple(sorted(prefs.extras)),
        match_key(prefs.free_text),
        dataset_version,
        prompt_version,
        settings.llm_model,
        settings.llm_effort,
        settings.candidates_k,
        settings.results_n,
        settings.budget_low_max,
        settings.budget_medium_max,
        settings.rating_prior_votes,
        settings.include_review_snippets,
    )


class ResultCache:
    """A least-recently-used cache of recommendation responses (P3-30)."""

    def __init__(self, max_entries: int = 256):
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.max_entries = max_entries
        self._items: OrderedDict[Hashable, RecommendationResponse] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    def get(self, key: Hashable) -> RecommendationResponse | None:
        """A copy of the cached response, marked as coming from the cache, or None."""
        with self._lock:
            response = self._items.get(key)
            if response is None:
                return None
            self._items.move_to_end(key)
            return response.model_copy(deep=True, update={"from_cache": True, "usage": None})

    def put(self, key: Hashable, response: RecommendationResponse) -> bool:
        """Store a successful AI response. Anything else is refused. Returns whether it was stored."""
        if response.status != "ok" or response.source != "ai":
            return False
        with self._lock:
            self._items[key] = response.model_copy(deep=True, update={"from_cache": False})
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)
        return True

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
