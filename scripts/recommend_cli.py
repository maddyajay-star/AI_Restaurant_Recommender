"""Development CLI: recommend restaurants from the command line.

With GROQ_API_KEY set (in .env), the LLM ranks the candidates and explains each pick;
without it, or with --no-ai, the rule-based ranking is used.

Run from the project root, after `python scripts/build_dataset.py`:
    python scripts/recommend_cli.py --location Koramangala --budget medium --cuisine Italian --min-rating 4.0
    python scripts/recommend_cli.py --location "Anywhere in Bangalore" --budget low --extra quick_service
    python scripts/recommend_cli.py --location HSR --budget high --json
    python scripts/recommend_cli.py --location Indiranagar --budget medium --extra family_friendly --no-ai --verbose

Exit codes: 0 results shown, 1 data problem, 2 invalid input, 3 no results
(city not covered, unknown location or cuisine, no matches).
"""

from __future__ import annotations

import argparse
import logging
import sys

from pydantic import ValidationError

from recommender.config import ConfigError, load_settings, prepare_environment
from recommender.data import DataUnavailableError
from recommender.models import BUDGETS, EXTRA_TO_TAG, Preferences, RecommendationResponse, budget_range
from recommender.service import recommend


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recommend Bangalore restaurants (baseline ranking, no AI).")
    parser.add_argument("--location", required=True, help='locality or area, or "Anywhere in Bangalore"')
    parser.add_argument("--budget", required=True, type=str.lower, choices=BUDGETS)
    parser.add_argument(
        "--cuisine", action="append", default=[], help="cuisine; repeat or separate with commas for several"
    )
    parser.add_argument("--min-rating", type=float, default=3.5, help="0.0 to 5.0 (default: %(default)s)")
    parser.add_argument("--include-unrated", action="store_true", help="also show new, not yet rated places")
    parser.add_argument(
        "--extra", action="append", default=[], help=f"one of: {', '.join(EXTRA_TO_TAG)}; repeat for several"
    )
    parser.add_argument("--free-text", default="", help='other wishes for the AI, e.g. "outdoor seating"')
    parser.add_argument("--no-ai", action="store_true", help="skip the LLM and use the rule-based ranking")
    parser.add_argument("--verbose", action="store_true", help="show log lines (tokens, timing, why the AI was skipped)")
    parser.add_argument("--json", action="store_true", help="print the full response as JSON")
    return parser.parse_args(argv)


def _why(reason: str | None) -> str:
    return {
        None: "",
        "ai_disabled": " (--no-ai)",
        "not_configured": ": GROQ_API_KEY is not set",
        "rate_limit": ": Groq rate limit reached, try again in a minute",
    }.get(reason, f": {reason.replace('_', ' ')}")


def print_response(response: RecommendationResponse, low_max: int, medium_max: int, show_usage: bool = False) -> None:
    _print_response(response, low_max, medium_max)
    u = response.usage
    if show_usage and u and u.calls:
        print(f"Tokens: {u.prompt_tokens:,} in / {u.completion_tokens:,} out "
              f"({u.reasoning_tokens:,} reasoning), {u.calls} call(s), {u.latency_seconds:.1f} s, model {u.model}")


def _print_response(response: RecommendationResponse, low_max: int, medium_max: int) -> None:
    if response.status != "ok":
        print(response.message)
        for suggestion in response.suggestions if response.status == "no_matches" else []:
            print(f"  - {suggestion}")
        for relaxation in response.relaxations:
            print(f"  (tried: {relaxation.message})")
        return

    if response.relaxations:
        print("Relaxed to find enough matches:")
        for relaxation in response.relaxations:
            print(f"  - {relaxation.message}")
        print()
    print(response.summary)
    if response.source == "fallback":
        print(f"(AI explanations unavailable{_why(response.fallback_reason)}; ranked by rating.)")
    elif response.from_cache:
        print("(AI ranking, from cache.)")
    else:
        print("(AI ranking.)")
    print()
    for pick in response.picks:
        r = pick.restaurant
        if r.rating is not None:
            rating = f"★ {r.rating:.1f} ({r.votes:,} votes)"
        else:
            rating = "New: not yet rated" if r.is_new else "No rating"
        cost = f"₹{r.cost_for_two:,} for two" if r.cost_for_two else "Cost not listed"
        band = f" ({r.budget_band}: {budget_range(r.budget_band, low_max, medium_max)})" if r.budget_band else ""
        print(f"#{pick.rank}  {r.name:<44} {rating}")
        print(f"    {' · '.join(r.cuisines) or 'Cuisine not listed':<44} {cost}{band}")
        print(f"    {' · '.join(r.rest_type) or 'Type not listed'} · {r.location or 'Location not listed'}")
        print(f"    Why it fits: {pick.explanation}")
        if pick.matched_preferences:
            print(f"    Matches: {', '.join(pick.matched_preferences)}")
        for caveat in pick.caveats:
            print(f"    ⚠ {caveat}")
        print()


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # ₹ and ★ on Windows consoles
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.ERROR, format="%(levelname)s %(name)s: %(message)s"
    )
    prepare_environment()
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2

    cuisines = [c.strip() for value in args.cuisine for c in value.split(",") if c.strip()]
    try:
        prefs = Preferences(
            location=args.location,
            budget=args.budget,
            cuisines=cuisines,
            min_rating=args.min_rating,
            include_unrated=args.include_unrated,
            extras=args.extra,
            free_text=args.free_text,
        )
    except ValidationError as exc:
        print("Invalid preferences:", file=sys.stderr)
        for error in exc.errors():
            field = ".".join(str(p) for p in error["loc"]) or "input"
            print(f"  - {field}: {error['msg']}", file=sys.stderr)
        return 2

    try:
        response = recommend(prefs, settings=settings, use_ai=not args.no_ai)
    except DataUnavailableError as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(response.model_dump_json(indent=2))
    else:
        print_response(response, settings.budget_low_max, settings.budget_medium_max, show_usage=args.verbose)
    return 0 if response.status == "ok" else 3


if __name__ == "__main__":
    sys.exit(main())
