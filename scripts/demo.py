"""Run the four demo scenarios from the terminal (Phase 6). The talk track is docs/demo.md.

    python scripts/demo.py                  # AI for steps 1 to 3 when GROQ_API_KEY is set
    python scripts/demo.py --offline        # never call the AI: every step is ranked by rating
    python scripts/demo.py --step relaxed   # one step (normal, relaxed, extras, fallback)
    python scripts/demo.py --pause          # wait for Enter between steps

Step 4 simulates an AI outage, so it works with or without a key and costs nothing. With a key, steps
1 to 3 make up to three real Groq calls (about 4,000 tokens each); the free tier allows about one a
minute, so the script waits between calls. If a call fails anyway, that step shows the rule-based
fallback, which is also what the app does.
Exit codes: 0 every step ran, 1 the dataset is missing, 2 invalid settings.
"""

from __future__ import annotations

import argparse
import logging
import sys

from recommend_cli import print_response  # the same folder

from recommender.config import ConfigError, load_settings, prepare_environment
from recommender.data import DataUnavailableError, load_dataset
from recommender.demo import DEMO_STEPS, DemoStep, OutageRanker
from recommender.evaluation import Pacer
from recommender.service import recommend


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # ₹ and ★ on Windows consoles
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--offline", action="store_true", help="never call the AI")
    parser.add_argument("--step", choices=[s.key for s in DEMO_STEPS], help="run one step only")
    parser.add_argument("--pause", action="store_true", help="wait for Enter between steps")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.ERROR, format="%(levelname)s %(name)s: %(message)s")  # no log lines on stage
    prepare_environment()
    try:
        settings = load_settings()
        dataset = load_dataset()
        dataset.check_budget_limits(settings.budget_low_max, settings.budget_medium_max)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    except DataUnavailableError as exc:
        print(f"{exc}\nBuild the data first: python scripts/build_dataset.py", file=sys.stderr)
        return 1

    live = not args.offline and bool(settings.groq_api_key)
    if not args.offline and not settings.groq_api_key:
        print("GROQ_API_KEY is not set, so steps 1 to 3 use the rule-based ranking (add the key to .env for AI picks).\n")
    steps: list[DemoStep] = [s for s in DEMO_STEPS if args.step in (None, s.key)]
    pacer = Pacer()

    for index, step in enumerate(steps):
        if args.pause and index:
            input("\nPress Enter for the next step ... ")
        print("=" * 100)
        print(step.title)
        print("Look for:", step.point)
        print("=" * 100)
        simulated = step.outage is not None
        if simulated:
            print(f"(simulated outage: the AI service answers '{step.outage}')\n")
            response = recommend(step.prefs, dataset=dataset, settings=settings, ranker=OutageRanker(step.outage))
        elif live:
            waited = pacer.wait()
            if waited >= 1:
                print(f"(waited {waited:.0f} s for the free tier's per-minute token limit)\n")
            response = recommend(step.prefs, dataset=dataset, settings=settings)
            if response.usage and response.usage.calls:
                pacer.used(response.usage.prompt_tokens + response.usage.completion_tokens)
        else:
            print("(offline: the AI is not called)\n")
            response = recommend(step.prefs, dataset=dataset, settings=settings, use_ai=False)
        print_response(response, settings.budget_low_max, settings.budget_medium_max, show_usage=True)
        print(f"Source: {response.source}" + (f" ({response.fallback_reason})" if response.fallback_reason else ""))
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
