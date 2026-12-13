"""Build the processed dataset: download zomato.csv, clean it, write the outputs.

Run from the project root:
    python scripts/build_dataset.py            # downloads only if data/raw/zomato.csv is missing
    python scripts/build_dataset.py --force    # downloads again

Writes data/processed/restaurants.parquet and data/processed/data_report.json.
Architecture.md section 5.1; implementation plan Phase 1.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from recommender import ingest
from recommender.config import (
    PROCESSED_DATA_DIR,
    RAW_CSV_PATH,
    ConfigError,
    load_settings,
    prepare_environment,
)
from recommender.data import DatasetError


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--force", action="store_true", help="download the CSV again even if it exists")
    parser.add_argument("--raw", type=Path, default=RAW_CSV_PATH, help="path of the raw CSV (default: %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=PROCESSED_DATA_DIR, help="output folder (default: %(default)s)")
    parser.add_argument(
        "--review-snippets",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="extract review snippets (default: INCLUDE_REVIEW_SNIPPETS setting)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prepare_environment()
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    include_reviews = settings.include_review_snippets if args.review_snippets is None else args.review_snippets

    started = time.perf_counter()
    try:
        downloaded = ingest.ensure_raw_csv(args.raw, settings.hf_dataset_revision, force=args.force)
        print(("Downloaded " if downloaded else "Using existing ") + str(args.raw))
        print("Cleaning" + (" (with review snippets; this takes several minutes)" if include_reviews else "") + "...")
        result = ingest.build(
            args.raw,
            args.out_dir,
            revision=settings.hf_dataset_revision,
            low_max=settings.budget_low_max,
            medium_max=settings.budget_medium_max,
            include_reviews=include_reviews,
        )
    except (ingest.IngestError, DatasetError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 1

    report = result.report
    rows = report["rows"]
    rating = report["parsing"]["rating"]
    cost = report["parsing"]["cost"]
    bands = report["budget_bands"]
    print(f"Rows:        {rows['raw_loaded']:,} loaded, {rows['bad_lines_skipped']} bad lines skipped, "
          f"{rows['duplicates_removed']:,} duplicates removed -> {rows['after_dedup']:,} restaurants")
    print(f"Ratings:     {rating['rated']:,} rated, {rating['new']:,} new, {rating['invalid']:,} invalid (raw rows)")
    print(f"Cost:        {cost['ok']:,} parsed, {cost['missing']:,} missing, {cost['invalid']:,} invalid (raw rows)")
    print(f"Budget:      low <= {bands['low_max']} < medium <= {bands['medium_max']} < high: "
          + ", ".join(f"{b} {n:,}" for b, n in bands["counts"].items()))
    print(f"Bangalore:   {'confirmed' if report['assumptions']['bangalore_only']['confirmed'] else 'NOT confirmed'}")
    for warning in report["warnings"]:
        print(f"WARNING:     {warning}")
    print(f"Version:     {report['dataset_version']}")
    print(f"Wrote {result.parquet_path} and {result.report_path} in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
