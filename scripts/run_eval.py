"""Phase 5: run the evaluation scenarios and compare runs.

    python scripts/run_eval.py --name rules --no-ai                 # rule-based baseline, free
    python scripts/run_eval.py --name base                          # live: every scenario, Groq
    python scripts/run_eval.py --name base --scenarios core         # the core subset only
    python scripts/run_eval.py --name low --effort low --scenarios core
    python scripts/run_eval.py --name small --model openai/gpt-oss-20b --scenarios core
    python scripts/run_eval.py --name k15 --k 15 --scenarios core
    python scripts/run_eval.py --name snip --snippets data/eval/with_snippets.parquet --scenarios S03,S12,S13
    python scripts/run_eval.py --report base                        # print a saved run
    python scripts/run_eval.py --recheck base                       # run the checks again on saved answers (no API call)
    python scripts/run_eval.py --compare base low small             # tables side by side
    python scripts/run_eval.py --side-by-side base rules S01,S02    # AI picks next to the baseline

Live runs spend the Groq key's quota: about 6,000 tokens a scenario, and the free tier allows
8,000 tokens a minute and about 200,000 a day. So a run is paced (one scenario a minute or so),
saves after every scenario, waits out a per-minute limit, and stops cleanly at the daily limit.
Run it again with the same --name to carry on where it stopped (use --fresh to start over).
`--max-tokens N` stops before a scenario that could take the run past N tokens.

Results go to tests/eval/results/<name>.json. Exit code: 0 finished, 1 a hard check failed,
2 setup problem, 3 stopped early (daily limit, token budget or a rejected request).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from recommender.config import ConfigError, Settings, load_settings, prepare_environment
from recommender.data import DataUnavailableError, Dataset, load_dataset
from recommender.evaluation import (
    RESULTS_DIR,
    compare,
    format_summary,
    load_run,
    load_scenarios,
    reevaluate,
    run_scenarios,
    save_run,
    select_scenarios,
    side_by_side,
    summarize,
)
from recommender.llm import GroqRanker


def results_path(name: str) -> Path:
    if not name or any(c in name for c in "/\\.") or name.startswith("-"):
        raise ValueError(f"run name {name!r}: use letters, digits, - and _ only")
    return RESULTS_DIR / f"{name}.json"


def build_settings(args: argparse.Namespace) -> Settings:
    settings = load_settings()
    changes = {}
    if args.model:
        changes["llm_model"] = args.model
    if args.effort:
        changes["llm_effort"] = args.effort
    if args.k:
        changes["candidates_k"] = args.k
    if args.snippets:
        changes["include_review_snippets"] = True
    return replace(settings, **changes)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="Run the Phase 5 evaluation scenarios.")
    p.add_argument("--name", help="name of the run; results go to tests/eval/results/<name>.json")
    p.add_argument("--scenarios", default="all", help="all, core, or ids like S01,S05 (default: all)")
    p.add_argument("--no-ai", action="store_true", help="rule-based ranking only: no key, no spend")
    p.add_argument("--model", help="Groq model, e.g. openai/gpt-oss-20b")
    p.add_argument("--effort", choices=["low", "medium", "high"], help="reasoning effort")
    p.add_argument("--k", type=int, help="candidates sent to the model (default from settings)")
    p.add_argument("--snippets", metavar="PARQUET", help="include review snippets; the dataset built with --review-snippets")
    p.add_argument("--max-tokens", type=int, help="stop before a scenario that could take the run past this many tokens")
    p.add_argument("--fresh", action="store_true", help="discard the saved results of this name and start over")
    p.add_argument("--report", metavar="NAME", help="print the summary of a saved run")
    p.add_argument("--recheck", metavar="NAME", help="run the checks again on a saved run's answers (no API call)")
    p.add_argument("--compare", nargs="+", metavar="NAME", help="compare saved runs (the first is the reference)")
    p.add_argument("--side-by-side", nargs=3, metavar=("AI", "RULES", "IDS"), help="AI run, rule-based run, scenario ids")
    args = p.parse_args(argv)

    try:
        if args.report:
            print(format_summary(load_run(results_path(args.report))))
            return 0
        if args.recheck:
            path = results_path(args.recheck)
            run = load_run(path)
            dataset = load_dataset(Path(args.snippets)) if args.snippets else load_dataset()
            if dataset.version != run["meta"]["dataset_version"]:
                print(f"The saved run used dataset {run['meta']['dataset_version'][:12]}, this is {dataset.version[:12]}. "
                      "Checks need the same data (pass --snippets PATH for a snippets run).", file=sys.stderr)
                return 2
            settings = replace(load_settings(), **run["meta"]["settings"])
            checked = reevaluate(run, load_scenarios(), dataset, settings)
            save_run(path, checked)
            print(format_summary(checked))
            return 0
        if args.compare:
            print(compare({n: load_run(results_path(n)) for n in args.compare}))
            return 0
        if args.side_by_side:
            ai, rules, ids = args.side_by_side
            print(side_by_side(load_run(results_path(ai)), load_run(results_path(rules)), ids.split(",")))
            return 0
    except (OSError, ValueError, KeyError, ConfigError, DataUnavailableError) as exc:
        print(f"Cannot read results: {exc}", file=sys.stderr)
        return 2

    if not args.name:
        p.error("--name is required to run scenarios")
    prepare_environment()
    try:
        path = results_path(args.name)
        settings = build_settings(args)
        dataset: Dataset = load_dataset(Path(args.snippets)) if args.snippets else load_dataset()
        scenarios = load_scenarios()
        if args.scenarios in ("all", "core"):
            chosen = select_scenarios(scenarios, core=args.scenarios == "core")
        else:
            chosen = select_scenarios(scenarios, ids=[s.strip() for s in args.scenarios.split(",") if s.strip()])
    except (ConfigError, DataUnavailableError, ValueError, OSError) as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return 2
    if args.snippets and not any(len(x) for x in dataset.frame["review_snippets"]):
        print(f"Setup problem: {args.snippets} holds no review snippets (build it with --review-snippets).", file=sys.stderr)
        return 2
    if not args.no_ai and not settings.groq_api_key:
        print("Setup problem: GROQ_API_KEY is not set (see .env.example). Use --no-ai for the rule-based run.", file=sys.stderr)
        return 2

    ranker = None if args.no_ai else GroqRanker(settings)
    print(f"Run '{args.name}': {len(chosen)} scenarios, "
          + ("rule-based" if args.no_ai else f"{settings.llm_model}, effort {settings.llm_effort}, K={settings.candidates_k}, "
             f"snippets {'on' if settings.include_review_snippets else 'off'}"))
    try:
        outcome = run_scenarios(chosen, dataset, settings, path=path, name=args.name, ranker=ranker,
                                ai=not args.no_ai, fresh=args.fresh, max_tokens=args.max_tokens)
    except ValueError as exc:
        print(f"Setup problem: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted. Everything finished so far is saved; run the same command to carry on.")
        return 3

    if not path.exists():  # stopped before the first scenario finished: there is nothing to summarise
        print(f"\nStopped early: {outcome.message}")
        print("Nothing was saved yet.")
        print(f"To carry on later: python scripts/run_eval.py --name {args.name} --scenarios {args.scenarios}")
        return 3
    run = load_run(path)
    print()
    print(format_summary(run))
    if outcome.skipped:
        print(f"\nAlready done in the saved file: {', '.join(outcome.skipped)}")
    if outcome.status != "complete":
        print(f"\nStopped early: {outcome.message}")
        print(f"Pending: {', '.join(outcome.pending)}")
        print(f"To carry on later: python scripts/run_eval.py --name {args.name} --scenarios {args.scenarios}")
        return 3
    hard_failed = [row for row in summarize(run)["checks"].values()
                   if row["severity"] == "hard" and row["passed"] < row["applicable"]]
    return 1 if hard_failed else 0


if __name__ == "__main__":
    sys.exit(main())
