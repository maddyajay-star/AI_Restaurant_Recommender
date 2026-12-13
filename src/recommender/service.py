"""recommend(prefs): one request from start to finish (Architecture.md sections 6 and 7).

Flow: resolve location and cuisine (early exits) -> check the result cache -> filter and
pre-rank -> ask the LLM to rank and explain -> validate and merge. Any LLM failure ends in
the deterministic fallback, so a request with valid preferences always gets an answer.
"""

from __future__ import annotations

import functools
import logging
import threading

from .cache import ResultCache, make_cache_key
from .config import Settings, load_settings
from .data import Dataset, load_dataset
from .fallback import recommend_fallback
from .filtering import (
    CuisineMatch,
    LocationMatch,
    Selection,
    no_match_suggestions,
    resolve_cuisines,
    resolve_location,
    select_candidates,
)
from .llm import GroqRanker, LLMFailure, Ranker
from .models import ANYWHERE, FallbackReason, Preferences, RecommendationResponse, Usage
from .prompting import PROMPT_VERSION, SYSTEM_PROMPT, build_user_message
from .validation import MergeOutcome, budget_amounts, validate_and_merge

logger = logging.getLogger("recommender.service")

MAX_ATTEMPTS = 2  # the first call, plus one retry after a bad answer (section 5.4)
# Failures that point at a developer or account problem, not a passing outage (P0-03, P3-25).
ERROR_REASONS = frozenset({"auth", "bad_request", "request_too_large", "unexpected"})

_default_cache: ResultCache | None = None
_default_cache_lock = threading.Lock()


def default_cache(settings: Settings) -> ResultCache:
    global _default_cache
    with _default_cache_lock:
        if _default_cache is None or _default_cache.max_entries != settings.cache_max_entries:
            _default_cache = ResultCache(settings.cache_max_entries)
        return _default_cache


@functools.lru_cache(maxsize=2)
def _default_ranker(settings: Settings) -> Ranker | None:
    """One Groq client per settings, reused across requests. None when no key is set."""
    return GroqRanker(settings) if settings.groq_api_key else None


def recommend(
    prefs: Preferences,
    *,
    dataset: Dataset | None = None,
    settings: Settings | None = None,
    ranker: Ranker | None = None,
    cache: ResultCache | None = None,
    use_ai: bool = True,
) -> RecommendationResponse:
    """Recommend restaurants for `prefs`.

    `ranker` and `cache` default to a Groq client (when GROQ_API_KEY is set) and a shared
    in-memory cache; tests pass fakes. With `use_ai=False`, or no key, the rule-based
    ranking is used. Raises DataUnavailableError if the processed dataset is missing, out
    of date, or built with other budget limits than the settings.
    """
    settings = settings or load_settings()
    dataset = dataset or load_dataset()
    dataset.check_budget_limits(settings.budget_low_max, settings.budget_medium_max)

    # Early exits 1 and 2: the location (P2-08 to P2-10). No filtering, no LLM call.
    location = resolve_location(prefs.location, dataset)
    if location.kind == "other_city":
        return RecommendationResponse(
            status="city_not_covered",
            message=f"Only Bangalore is covered. \"{prefs.location}\" is outside the dataset.",
            suggestions=[ANYWHERE],
        )
    if location.kind == "unknown":
        hint = f" Did you mean {', '.join(location.suggestions)}?" if location.suggestions else ""
        return RecommendationResponse(
            status="unknown_location",
            message=f"Location \"{prefs.location}\" not found in Bangalore.{hint}",
            suggestions=list(location.suggestions),
        )

    cuisine = resolve_cuisines(prefs.cuisines, dataset)
    if cuisine.unknown:  # P2-15, P2-17
        unknown = ", ".join(f'"{c}"' for c in cuisine.unknown)
        hint = f" Did you mean {', '.join(cuisine.suggestions)}?" if cuisine.suggestions else ""
        return RecommendationResponse(
            status="unknown_cuisine",
            message=f"Cuisine {unknown} not found in the dataset.{hint}",
            suggestions=list(cuisine.suggestions),
        )

    reason: FallbackReason | None
    if not use_ai:
        ranker, reason = None, "ai_disabled"
    else:
        ranker = ranker or _default_ranker(settings)
        reason = None if ranker is not None else "not_configured"

    cache_key = None
    if ranker is not None:
        cache = cache if cache is not None else default_cache(settings)
        cache_key = make_cache_key(
            prefs, location.name or prefs.location,
            dataset_version=dataset.version, prompt_version=PROMPT_VERSION, settings=settings,
        )
        if (hit := cache.get(cache_key)) is not None:
            _log_request(prefs, settings, hit, reason=None)
            return hit

    selection = select_candidates(
        prefs,
        location,
        cuisine,
        dataset,
        candidates_k=settings.candidates_k,
        results_n=settings.results_n,
        prior_votes=settings.rating_prior_votes,
        low_max=settings.budget_low_max,
        medium_max=settings.budget_medium_max,
    )

    # Early exit 3: nothing even after relaxing (P2-29).
    if not selection.candidates:
        what = f"{cuisine.label()} restaurants" if cuisine.label() else "restaurants"
        return RecommendationResponse(
            status="no_matches",
            message=f"No {what} {location.label()} match, even after relaxing the rating, budget and area.",
            suggestions=no_match_suggestions(prefs, location, cuisine, dataset, selection.limits),
            relaxations=selection.relaxations,
        )

    usage = None
    if ranker is not None:
        response, reason, usage = _rank_with_llm(ranker, prefs, selection, location, cuisine, settings)
        if response is not None:
            cache.put(cache_key, response)  # AI results only (P3-28)
            _log_request(prefs, settings, response, reason=None)
            return response

    picks, summary = recommend_fallback(selection.candidates, prefs, location, cuisine, settings.results_n)
    response = RecommendationResponse(
        status="ok",
        picks=picks,
        summary=summary,
        relaxations=selection.relaxations,
        source="fallback",
        fallback_reason=reason,
        candidates_considered=len(selection.candidates),
        usage=usage,
    )
    _log_request(prefs, settings, response, reason=reason)
    return response


def _rank_with_llm(
    ranker: Ranker,
    prefs: Preferences,
    selection: Selection,
    location: LocationMatch,
    cuisine: CuisineMatch,
    settings: Settings,
) -> tuple[RecommendationResponse | None, FallbackReason | None, Usage]:
    """Ask the LLM, validate, retry once on a bad answer. Returns (response, None, usage) on
    success, or (None, reason, usage) when the caller should fall back. Never raises."""
    candidates = selection.candidates
    requested = min(settings.results_n, len(candidates))
    user = build_user_message(
        prefs,
        selection.relaxations,
        candidates,
        picks_wanted=requested,
        low_max=settings.budget_low_max,
        medium_max=settings.budget_medium_max,
        include_snippets=settings.include_review_snippets,
    )
    allowed_ratings = {prefs.min_rating}
    for relaxation in selection.relaxations:
        if relaxation.kind == "rating":
            allowed_ratings |= {float(relaxation.original), float(relaxation.relaxed)}
    allowed_amounts = budget_amounts(settings.budget_low_max, settings.budget_medium_max)

    usage = Usage()
    reason: FallbackReason = "unexpected"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            # Only the first call gets transport retries, which bounds the worst-case wait.
            reply = ranker.rank(SYSTEM_PROMPT, user, transport_retries=None if attempt == 1 else 0)
        except LLMFailure as failure:
            _add_usage(usage, failure)
            reason = failure.reason
            _log_failure(failure, attempt)
            if failure.worth_retrying and attempt < MAX_ATTEMPTS:
                continue
            return None, reason, usage
        except Exception:  # a bug or an unmapped error must never break the request
            logger.exception("unexpected error in the LLM call")
            return None, "unexpected", usage

        _add_usage(usage, reply)
        outcome = validate_and_merge(
            reply.result,
            candidates,
            requested=requested,
            prefs=prefs,
            location=location,
            cuisine=cuisine,
            allowed_ratings=allowed_ratings,
            allowed_amounts=allowed_amounts,
        )
        _log_outcome(outcome, attempt)
        if outcome.ok:
            response = RecommendationResponse(
                status="ok",
                picks=outcome.picks,
                summary=outcome.summary,
                relaxations=selection.relaxations,
                source="ai",
                candidates_considered=len(candidates),
                usage=usage,
            )
            return response, None, usage
        reason = "too_few_picks"
    return None, reason, usage


def _add_usage(usage: Usage, call) -> None:
    usage.calls += 1
    usage.prompt_tokens += call.prompt_tokens
    usage.completion_tokens += call.completion_tokens
    usage.reasoning_tokens += call.reasoning_tokens
    usage.latency_seconds = round(usage.latency_seconds + call.latency_seconds, 3)
    usage.model = getattr(call, "model", None) or usage.model


# --- Logging (P3-20, P3-31) -----------------------------------------------------------


def describe_preferences(prefs: Preferences, settings: Settings) -> str:
    """Preferences for a log line. Free text can contain personal details, so only its length
    is logged unless LOG_FREE_TEXT is on (development)."""
    text = f"free_text={prefs.free_text!r}" if settings.log_free_text else f"free_text_chars={len(prefs.free_text)}"
    return (
        f"location={prefs.location!r} budget={prefs.budget} cuisines={prefs.cuisines} "
        f"min_rating={prefs.min_rating} include_unrated={prefs.include_unrated} extras={prefs.extras} {text}"
    )


def _log_request(prefs: Preferences, settings: Settings, response: RecommendationResponse, reason: str | None) -> None:
    u = response.usage
    logger.info(
        "recommend %s candidates=%d picks=%d source=%s fallback_reason=%s cache_hit=%s "
        "calls=%d prompt_tokens=%d completion_tokens=%d reasoning_tokens=%d latency_s=%.1f model=%s",
        describe_preferences(prefs, settings),
        response.candidates_considered,
        len(response.picks),
        response.source,
        reason,
        response.from_cache,
        u.calls if u else 0,
        u.prompt_tokens if u else 0,
        u.completion_tokens if u else 0,
        u.reasoning_tokens if u else 0,
        u.latency_seconds if u else 0.0,
        u.model if u else None,
    )


def _log_failure(failure: LLMFailure, attempt: int) -> None:
    level = logging.ERROR if failure.reason in ERROR_REASONS else logging.WARNING
    logger.log(
        level,
        "llm call failed attempt=%d reason=%s detail=%s prompt_tokens=%d latency_s=%.1f",
        attempt, failure.reason, failure.message, failure.prompt_tokens, failure.latency_seconds,
    )


def _log_outcome(outcome: MergeOutcome, attempt: int) -> None:
    if (outcome.dropped or outcome.template_explanations or outcome.summary_named_hidden
            or outcome.number_mismatches or not outcome.ok):
        logger.warning(
            "llm answer attempt=%d ok=%s picks=%d/%d dropped=%d unknown_ids=%d duplicate_ids=%d "
            "template_explanations=%d wrong_subject=%d summary_named_hidden=%s summary_replaced=%s number_mismatches=%s",
            attempt, outcome.ok, len(outcome.picks), outcome.requested, outcome.dropped,
            outcome.unknown_ids, outcome.duplicate_ids, outcome.template_explanations,
            outcome.wrong_subject, outcome.summary_named_hidden, outcome.summary_replaced, outcome.number_mismatches,
        )
