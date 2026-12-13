"""Data models shared by the recommender, the CLI and (later) the UI and LLM layer.

Architecture.md sections 5.2 (preferences) and 5.5 (what a result shows).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Budget = Literal["low", "medium", "high"]
BUDGETS: tuple[str, ...] = ("low", "medium", "high")

# Extras the user can tick, and the dataset tag each one maps to (section 5.1 step 5).
Extra = Literal["family_friendly", "quick_service", "delivery", "table_booking"]
EXTRA_TO_TAG: dict[str, str] = {
    "family_friendly": "family_dining",
    "quick_service": "quick_service",
    "delivery": "delivers",
    "table_booking": "table_booking",
}
EXTRA_LABELS: dict[str, str] = {
    "family_friendly": "family-friendly",
    "quick_service": "quick service",
    "delivery": "delivery",
    "table_booking": "table booking",
}
# Tags that are a guess from the restaurant type, not a stated fact (section 3, fact 7).
INFERRED_TAGS = {"family_dining", "quick_service"}

FREE_TEXT_MAX_CHARS = 500  # edge case P2-06
ANYWHERE = "Anywhere in Bangalore"


def _normalize_extra(value: Any) -> Any:
    if isinstance(value, str):
        return "_".join(value.strip().lower().replace("-", " ").split())
    return value


class Preferences(BaseModel):
    """What the user asked for. Validation errors name the allowed values (P2-01, P2-02)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    location: str = Field(min_length=1, max_length=100)
    budget: Budget
    cuisines: list[str] = Field(default_factory=list, max_length=50)
    min_rating: float = Field(default=3.5, ge=0.0, le=5.0, allow_inf_nan=False)
    include_unrated: bool = False
    extras: list[Extra] = Field(default_factory=list)
    free_text: str = ""

    @field_validator("location", mode="before")
    @classmethod
    def _strip_location(cls, value: Any) -> Any:
        return " ".join(value.split()) if isinstance(value, str) else value

    @field_validator("budget", mode="before")
    @classmethod
    def _lower_budget(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("cuisines", mode="before")
    @classmethod
    def _clean_cuisines(cls, value: Any) -> Any:
        if not isinstance(value, (list, tuple)):
            return value
        seen: set[str] = set()
        cleaned = []
        for item in value:
            if not isinstance(item, str):
                return value  # let pydantic report the type error
            name = " ".join(item.split())
            if name and name.casefold() not in seen:
                seen.add(name.casefold())
                cleaned.append(name)
        return cleaned

    @field_validator("min_rating")
    @classmethod
    def _round_rating(cls, value: float) -> float:
        return round(value, 1)  # P2-20: compare at one decimal place

    @field_validator("extras", mode="before")
    @classmethod
    def _clean_extras(cls, value: Any) -> Any:
        if not isinstance(value, (list, tuple)):
            return value
        normalized = [_normalize_extra(v) for v in value]
        return list(dict.fromkeys(normalized))

    @field_validator("free_text", mode="before")
    @classmethod
    def _clean_free_text(cls, value: Any) -> Any:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()[:FREE_TEXT_MAX_CHARS]  # P2-05, P2-06
        return value


class Restaurant(BaseModel):
    """Facts about one restaurant, straight from the processed dataset."""

    id: str
    name: str
    address: str | None
    location: str | None
    areas: list[str]
    listing_types: list[str]
    cuisines: list[str]
    cost_for_two: int | None
    budget_band: Budget | None
    rating: float | None
    votes: int
    is_new: bool
    rest_type: list[str]
    dish_liked: list[str]
    online_order: bool | None
    book_table: bool | None
    tags: list[str]
    review_snippets: list[str]

    @property
    def is_rated(self) -> bool:
        return self.rating is not None


class Candidate(BaseModel):
    """A restaurant that passed the filters, with its pre-rank score and caveats."""

    restaurant: Restaurant
    score: float | None  # vote-weighted rating plus extras boost; None when unrated
    matched_extras: list[Extra]
    caveats: list[str]  # one per original limit it misses after relaxing (P2-30)
    missed_limits: list[Literal["rating", "budget", "location"]] = Field(default_factory=list)

    @property
    def meets_original_limits(self) -> bool:
        return not self.missed_limits


class Relaxation(BaseModel):
    """One constraint loosened for the whole search (section 5.3 step 2)."""

    kind: Literal["rating", "budget", "location"]
    original: str
    relaxed: str
    message: str


class Recommendation(BaseModel):
    rank: int
    restaurant: Restaurant
    explanation: str
    matched_preferences: list[str]
    caveats: list[str]


Status = Literal["ok", "city_not_covered", "unknown_location", "unknown_cuisine", "no_matches"]

# Why the rule-based ranking was used instead of the LLM (Architecture.md section 7).
FallbackReason = Literal[
    "ai_disabled",  # the caller asked for no AI (--no-ai)
    "not_configured",  # no GROQ_API_KEY
    "timeout",
    "connection",
    "rate_limit",  # HTTP 429
    "server_error",  # HTTP 5xx
    "auth",  # HTTP 401 or 403
    "bad_request",  # HTTP 400, 404 or 422: a developer error
    "request_too_large",  # HTTP 413: the prompt exceeds the token limit
    "api_error",
    "truncated",  # finish_reason "length": the JSON was cut off
    "empty",  # no answer, or no picks
    "invalid_output",  # not JSON, or not the schema
    "too_few_picks",  # fewer than half the requested picks were valid candidates
    "unexpected",
]


class Usage(BaseModel):
    """What the LLM calls for one response cost, summed over attempts (Architecture.md section 12)."""

    model: str | None = None  # the model that served the last call
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0  # includes reasoning tokens
    reasoning_tokens: int = 0
    latency_seconds: float = 0.0


class RecommendationResponse(BaseModel):
    status: Status
    message: str | None = None  # for the early exits
    suggestions: list[str] = Field(default_factory=list)
    picks: list[Recommendation] = Field(default_factory=list)
    summary: str = ""
    relaxations: list[Relaxation] = Field(default_factory=list)
    source: Literal["ai", "fallback"] = "fallback"
    fallback_reason: FallbackReason | None = None  # set when source is "fallback" after an ok search
    candidates_considered: int = 0
    usage: Usage | None = None  # None when no LLM call was made
    from_cache: bool = False


def budget_range(band: str, low_max: int, medium_max: int) -> str:
    """The rupee range of a band, for messages and the UI: "₹301–700"."""
    if band == "low":
        return f"up to ₹{low_max:,}"
    if band == "medium":
        return f"₹{low_max + 1:,}–{medium_max:,}"
    return f"over ₹{medium_max:,}"
