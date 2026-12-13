"""Release check: make sure no secret or raw data is about to be committed (P6-07).

Run it before a release or a push, and (optionally) as a pre-commit hook:
    python scripts/check_release.py              # everything Git would commit, plus the history
    python scripts/check_release.py --staged     # only what is staged (the hook uses this)
    git config core.hooksPath .githooks          # run it before every commit (macOS/Linux: also chmod +x .githooks/pre-commit)

It needs only Python and Git (no packages). It never prints a secret.
Exit codes: 0 nothing wrong (warnings allowed), 1 a problem was found, 2 not a Git repository.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))  # works without `pip install`

from recommender.release_check import GitUnavailableError, check, errors  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--staged", action="store_true", help="check only the staged files (for a pre-commit hook)")
    parser.add_argument("--no-history", action="store_true", help="skip the search through past commits")
    parser.add_argument("--root", type=Path, default=ROOT, help="the project folder (default: this project)")
    args = parser.parse_args(argv)

    try:
        findings = check(args.root, staged_only=args.staged, history=not args.no_history)
    except GitUnavailableError as exc:
        print(f"Release check could not run: {exc}", file=sys.stderr)
        return 2

    for finding in findings:
        print(finding, file=sys.stderr if finding.severity == "error" else sys.stdout)
    bad = errors(findings)
    if bad:
        print(
            f"\nRelease check FAILED: {len(bad)} problem(s). Fix them before committing or pushing. "
            "If a real key is listed, revoke it in the provider's console: removing it from the files is not enough.",
            file=sys.stderr,
        )
        return 1
    scope = "staged files" if args.staged else "files Git would commit"
    extra = "" if args.no_history or args.staged else " and the commit history"
    print(f"Release check passed: no .env, raw data or key-like text in the {scope}{extra}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
