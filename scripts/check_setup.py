"""Check that this machine is ready to run the app, and say what to fix if not (P6-02, P6-04, P6-08).

    python scripts/check_setup.py             # key, settings, packages, dataset, secrets in Git
    python scripts/check_setup.py --no-ai     # the same, but running without a Groq key is fine
    python scripts/check_setup.py --live      # also make one small real Groq call (about $0.0001)

It reports every problem it finds, with how to fix it, and exits with 1 if any must be fixed.
Exit codes: 0 ready (warnings allowed), 1 something must be fixed.
"""

from __future__ import annotations

import argparse
import sys

from recommender.config import prepare_environment
from recommender.setup_check import failed, run_checks

MARK = {"ok": "[ ok ]", "warn": "[warn]", "fail": "[FAIL]"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-ai", action="store_true", help="a missing GROQ_API_KEY is only a warning")
    parser.add_argument("--live", action="store_true", help="also check the key with one small real call to Groq")
    args = parser.parse_args(argv)

    prepare_environment()  # reads .env; real environment variables win
    checks = run_checks(allow_no_key=args.no_ai)
    for check in checks:
        print(f"{MARK[check.status]} {check.name}: {check.detail}")
        if check.fix and check.status != "ok":
            print(f"       fix: {check.fix}")

    problems = failed(checks)
    if problems:
        print(f"\nNot ready: {len(problems)} thing(s) to fix (see above).", file=sys.stderr)
        return 1
    if args.live:
        print("\nChecking the key with one real call to Groq ...")
        import smoke_test_llm  # the same folder

        if smoke_test_llm.main() != 0:
            return 1
    print("\nReady. Start the app with: streamlit run app/streamlit_app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
