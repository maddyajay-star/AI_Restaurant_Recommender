"""Offline ingestion pipeline: download zomato.csv, clean it, write the outputs.

Called by scripts/build_dataset.py. Kept in the package so each step can be
tested on small hand-made files. Architecture.md section 5.1.
"""

from __future__ import annotations

import csv
import errno
import json
import os
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import data
from .config import HF_DATASET_FILE, HF_DATASET_REPO

# Row count of the pinned revision. A large difference is a warning (P1-05).
EXPECTED_RAW_ROWS = 51_717
ROW_COUNT_TOLERANCE = 0.05

MIN_FREE_BYTES_DOWNLOAD = 700 * 1024**2  # 574 MB file plus headroom (P1-03)
MIN_FREE_BYTES_OUTPUT = 100 * 1024**2

REVIEW_CHUNK_ROWS = 5_000  # chunked reading when review snippets are on (P1-10)



class IngestError(RuntimeError):
    """A failure with a message fit to show the person running the script."""


class SchemaError(IngestError):
    def __init__(self, missing: list[str], found: list[str]):
        self.missing = missing
        super().__init__(
            "The dataset's columns have changed. Missing: "
            + ", ".join(missing)
            + "\nColumns found: "
            + ", ".join(found)
            + "\nCheck HF_DATASET_REVISION, or update the column list in recommender/data.py."
        )


# --- Download (P1-01 to P1-05) -----------------------------------------------------

Downloader = Callable[[str, Path, bool], Path]


def ensure_free_space(directory: Path, needed_bytes: int, purpose: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    if free < needed_bytes:
        raise IngestError(
            f"Not enough disk space for the {purpose} in {directory}: "
            f"{free / 1024**2:,.0f} MB free, about {needed_bytes / 1024**2:,.0f} MB needed."
        )


def hf_download(revision: str, raw_csv: Path, force: bool) -> Path:
    """Download the pinned file with huggingface_hub.

    huggingface_hub writes to a `.incomplete` file under `<dir>/.cache/` and only
    moves it into place when complete, so an interrupted download never leaves a
    truncated zomato.csv, and a re-run resumes it (P1-01, P1-02).
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import (
        EntryNotFoundError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )

    try:
        path = hf_hub_download(
            repo_id=HF_DATASET_REPO,
            filename=HF_DATASET_FILE,
            repo_type="dataset",
            revision=revision,
            local_dir=raw_csv.parent,
            force_download=force,
        )
    except RevisionNotFoundError as exc:
        raise IngestError(f"Dataset revision {revision!r} not found on Hugging Face. Check HF_DATASET_REVISION.") from exc
    except RepositoryNotFoundError as exc:
        raise IngestError(
            f"Dataset {HF_DATASET_REPO} not found on Hugging Face. It may have been removed; "
            "restore data/raw/zomato.csv from a backup (see README)."
        ) from exc
    except EntryNotFoundError as exc:
        raise IngestError(f"{HF_DATASET_FILE} is not in revision {revision!r} of {HF_DATASET_REPO}.") from exc
    except LocalEntryNotFoundError as exc:
        raise IngestError(
            "Could not reach huggingface.co to download the dataset. Check your network, "
            "firewall or HTTPS_PROXY, then run the script again (the download resumes)."
        ) from exc
    except HfHubHTTPError as exc:
        raise IngestError(f"Hugging Face returned an error while downloading: {exc}") from exc
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise IngestError(f"Disk full while downloading to {raw_csv.parent}.") from exc
        raise IngestError(f"Could not download the dataset: {exc}") from exc

    path = Path(path)
    if path.resolve() != raw_csv.resolve():
        shutil.move(str(path), raw_csv)
    return raw_csv


def ensure_raw_csv(
    raw_csv: Path, revision: str, force: bool = False, downloader: Downloader | None = None
) -> bool:
    """Make sure the raw CSV exists. Returns True if it was downloaded.

    An existing file is reused unless `force` is set (P1-04).
    """
    if raw_csv.exists() and not force:
        return False
    ensure_free_space(raw_csv.parent, MIN_FREE_BYTES_DOWNLOAD, "download")
    (downloader or hf_download)(revision, raw_csv, force)
    if not raw_csv.exists():
        raise IngestError(f"The download finished but {raw_csv} is missing.")
    return True


# --- Reading the CSV (P1-05, P1-07 to P1-11) ---------------------------------------


def required_raw_columns(include_reviews: bool) -> list[str]:
    columns = list(data.RAW_TO_CLEAN_COLUMNS)
    if include_reviews:
        columns.append(data.REVIEWS_RAW_COLUMN)
    return columns


def check_schema(found: list[str], include_reviews: bool) -> None:
    """Raise SchemaError listing every expected column that is missing."""
    missing = [c for c in required_raw_columns(include_reviews) if c not in found]
    if missing:
        raise SchemaError(missing, list(found))


@dataclass
class RawRead:
    frame: pd.DataFrame  # renamed to snake_case; review_snippets added if enabled
    rows_loaded: int  # data rows kept
    bad_lines_skipped: int
    bad_line_numbers: list[int] = field(default_factory=list)  # first few, 1-based file lines
    review_parse_failures: int = 0
    warnings: list[str] = field(default_factory=list)


@dataclass
class StructureCheck:
    records: int  # data records, excluding the header and blank lines
    malformed: list[int]  # 0-based record indexes with the wrong number of fields
    malformed_lines: list[int]  # 1-based line numbers where those records start


def check_structure(raw_csv: Path, expected_fields: int) -> StructureCheck:
    """Find records whose field count differs from the header's (P1-09).

    pandas silently accepts extra fields when `usecols` is given, and pads
    missing ones, so a line with broken quoting would load as a misaligned row.
    The csv module parses records the same way and lets us count fields; on the
    full file this pass takes a few seconds.
    """
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))  # reviews_list cells exceed 1 MB
    malformed: list[int] = []
    lines: list[int] = []
    records = 0
    with raw_csv.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)  # header
        line = reader.line_num
        for row in reader:
            if row:  # blank lines are skipped, as pandas does
                if len(row) != expected_fields:
                    malformed.append(records)
                    lines.append(line + 1)
                records += 1
            line = reader.line_num
    return StructureCheck(records, malformed, lines)


def read_raw_csv(
    raw_csv: Path,
    include_reviews: bool = False,
    chunk_rows: int = REVIEW_CHUNK_ROWS,
) -> RawRead:
    """Read the needed columns as UTF-8 text and rename them to snake_case.

    Every value is read as a string (blank cells stay ""), so the cleaning
    functions see exactly what is in the file. Records with the wrong number of
    fields (broken quoting) are dropped and counted, never loaded misaligned (P1-09).
    """
    try:
        header = pd.read_csv(raw_csv, nrows=0, encoding="utf-8").columns.tolist()
        structure = check_structure(raw_csv, len(header))
    except UnicodeDecodeError as exc:
        raise IngestError(f"{raw_csv} is not valid UTF-8. Re-download it with --force.") from exc
    except pd.errors.EmptyDataError as exc:
        raise IngestError(f"{raw_csv} is empty. Re-download it with --force.") from exc
    check_schema(header, include_reviews)

    usecols = required_raw_columns(include_reviews)
    options: dict[str, Any] = dict(
        usecols=usecols,
        encoding="utf-8",
        dtype=str,
        keep_default_na=False,  # a restaurant called "NA" stays "NA"
        na_values=[],
    )
    bad = set(structure.malformed)
    rows_seen = 0
    review_failures = 0
    try:
        if include_reviews:
            parts = []
            for chunk in pd.read_csv(raw_csv, chunksize=chunk_rows, **options):
                rows_seen += len(chunk)
                chunk = chunk.drop(index=[i for i in chunk.index if i in bad])
                pairs = [data.extract_review_snippets(v) for v in chunk[data.REVIEWS_RAW_COLUMN]]
                review_failures += sum(1 for _, ok in pairs if not ok)
                chunk = chunk.drop(columns=[data.REVIEWS_RAW_COLUMN])
                chunk["review_snippets"] = [s for s, _ in pairs]
                parts.append(chunk)
            frame = pd.concat(parts) if parts else pd.DataFrame(columns=usecols)
        else:
            frame = pd.read_csv(raw_csv, **options)
            rows_seen = len(frame)
            frame = frame.drop(index=[i for i in bad if i in frame.index])
    except UnicodeDecodeError as exc:
        raise IngestError(f"{raw_csv} is not valid UTF-8. Re-download it with --force.") from exc
    except pd.errors.ParserError as exc:
        raise IngestError(f"{raw_csv} could not be parsed: {exc}. Re-download it with --force.") from exc
    except MemoryError as exc:
        raise IngestError("Ran out of memory reading the CSV. Close other programs and retry.") from exc

    if rows_seen != structure.records:
        raise IngestError(
            f"{raw_csv} parsed inconsistently ({rows_seen:,} rows by pandas, {structure.records:,} "
            "by the structure check). Re-download it with --force."
        )
    frame = frame.rename(columns=data.RAW_TO_CLEAN_COLUMNS).reset_index(drop=True)
    return RawRead(
        frame=frame,
        rows_loaded=len(frame),
        bad_lines_skipped=len(structure.malformed),
        bad_line_numbers=structure.malformed_lines[:20],
        review_parse_failures=review_failures,
    )


def row_count_warning(rows_loaded: int, expected: int = EXPECTED_RAW_ROWS) -> str | None:
    """A warning when the row count differs from the pinned revision's by > 5% (P1-05, P1-02)."""
    if expected and abs(rows_loaded - expected) / expected > ROW_COUNT_TOLERANCE:
        return (
            f"Loaded {rows_loaded:,} rows, expected about {expected:,}. The file may be truncated "
            "(re-download with --force) or the dataset may have changed upstream."
        )
    return None


# --- Report (P1-16, P1-17, P1-22, P1-25, P1-28, P1-30, P1-49) ---------------------


def _value_counts(values) -> dict[str, int]:
    series = pd.Series(list(values), dtype=object)
    counts = series.value_counts(dropna=False)
    items = sorted(
        (("" if data.is_missing(k) else str(k), int(v)) for k, v in counts.items()),
        key=lambda kv: (-kv[1], kv[0]),
    )
    return dict(items)


def _list_value_counts(lists) -> dict[str, int]:
    return _value_counts(item for items in lists for item in items)


def _null_rates_raw(frame: pd.DataFrame) -> dict[str, float]:
    return {
        column: round(float(frame[column].map(data.is_missing).mean()), 4)
        for column in frame.columns
        if column != "review_snippets"
    }


def _null_rates_processed(df: pd.DataFrame) -> dict[str, float]:
    rates = {}
    for column in df.columns:
        if column in data.LIST_COLUMNS:
            rate = df[column].map(len).eq(0).mean()
        else:
            rate = df[column].isna().mean()
        rates[column] = round(float(rate), 4)
    return rates


def _rating_histogram(ratings: pd.Series) -> dict[str, int]:
    bins = {}
    for low in np.arange(1.0, 5.0, 0.5):
        high = low + 0.4 if low < 4.5 else 5.0
        label = f"{low:.1f}-{high:.1f}"
        bins[label] = int(((ratings >= low - 1e-9) & (ratings <= high + 1e-9)).sum())
    return bins


def check_bangalore(df: pd.DataFrame) -> dict[str, Any]:
    """Evidence for the Bangalore-only assumption (Architecture.md section 3, fact 1)."""
    flagged_areas = sorted(
        {v for v in df["location"].dropna() if data.names_other_city(v)}
        | {v for vs in df["listed_in_city"] for v in vs if data.names_other_city(v)}
    )
    addresses = df["address"].dropna().str.casefold()
    mentions_bangalore = addresses.map(data.names_bangalore)
    other_city_only = addresses[~mentions_bangalore].map(data.names_other_city)
    share = float(mentions_bangalore.mean()) if len(addresses) else 0.0
    return {
        "confirmed": not flagged_areas and share >= 0.9,
        "areas_or_localities_naming_another_city": flagged_areas,
        "addresses_mentioning_bangalore_share": round(share, 4),
        "addresses_naming_another_city_and_not_bangalore": int(other_city_only.sum()),
    }


def build_report(
    raw: RawRead,
    process_stats: dict[str, Any],
    df: pd.DataFrame,
    *,
    dataset_version: str,
    revision: str,
    raw_file_bytes: int | None,
    low_max: int,
    medium_max: int,
    include_reviews: bool,
) -> dict[str, Any]:
    """Assemble data_report.json. No timestamps, so identical input gives an identical file (P1-48)."""
    cleaning = process_stats["cleaning"]
    dedup = process_stats["deduplication"]
    raw_frame = raw.frame
    total_raw = raw.rows_loaded

    report_warnings = list(raw.warnings)
    if (msg := row_count_warning(total_raw)) is not None:
        report_warnings.append(msg)

    rating_counts = cleaning["rating_status_raw_rows"]
    cost_counts = cleaning["cost_status_raw_rows"]
    ratings = df["rating"].dropna().astype(float)
    costs = df["cost_for_two"].dropna().astype(int)

    raw_rate_values = raw_frame["rate"].map(lambda v: "" if data.is_missing(v) else str(v).strip())
    non_numeric_rates = raw_rate_values[~raw_rate_values.str.fullmatch(r"\d+(\.\d+)?\s*/\s*5")]
    plain_numbers = raw_rate_values.str.fullmatch(r"\d+(\.\d+)?")
    bangalore = check_bangalore(df)

    percentiles = (1, 5, 10, 25, 33, 50, 67, 75, 90, 95, 99)
    band_counts = _value_counts(df["budget_band"])
    budget = {
        "low_max": low_max,
        "medium_max": medium_max,
        "counts": {b: band_counts.get(b, 0) for b in (*data.BUDGET_BANDS, "")},
        "shares": {b: round(band_counts.get(b, 0) / len(df), 4) if len(df) else 0.0 for b in data.BUDGET_BANDS},
    }
    budget["counts"]["missing_cost"] = budget["counts"].pop("")

    return {
        "dataset_version": dataset_version,
        "source": {
            "repo": HF_DATASET_REPO,
            "file": HF_DATASET_FILE,
            "revision": revision,
            "raw_file_bytes": raw_file_bytes,
        },
        "warnings": report_warnings,
        "rows": {
            "raw_loaded": total_raw,
            "expected_raw": EXPECTED_RAW_ROWS,
            "bad_lines_skipped": raw.bad_lines_skipped,
            "bad_line_numbers": raw.bad_line_numbers,
            "dropped_no_name": cleaning["rows_dropped_no_name"],
            "before_dedup": dedup["rows_before"],
            "after_dedup": dedup["rows_after"],
            "duplicates_removed": dedup["duplicates_removed"],
            "deduped_on_name_and_location": dedup["keyed_on_location_no_address"],
        },
        "assumptions": {
            "bangalore_only": bangalore,
            "ratings_are_text": {
                "confirmed": bool((~plain_numbers).any()),
                "distinct_raw_values": int(raw_rate_values.nunique()),
                "values_without_a_number": _value_counts(non_numeric_rates),
            },
            "costs_have_thousands_separators": {
                "confirmed": cleaning["costs_with_thousands_separator"] > 0,
                "raw_rows": cleaning["costs_with_thousands_separator"],
            },
            "duplicates_present": {
                "confirmed": dedup["duplicates_removed"] > 0,
                "duplicates_removed": dedup["duplicates_removed"],
            },
            "encoding_damage": {
                "confirmed": cleaning["names_repaired"] + cleaning["addresses_repaired"] > 0,
                "distinct_names_repaired": cleaning["names_repaired"],
                "distinct_addresses_repaired": cleaning["addresses_repaired"],
            },
        },
        "parsing": {
            "rating": {
                **rating_counts,
                "total": total_raw,
                "all_accounted": sum(rating_counts.values()) == total_raw,
                "invalid_values": cleaning["invalid_rating_values"],
            },
            "cost": {
                **cost_counts,
                "total": total_raw,
                "all_accounted": sum(cost_counts.values()) == total_raw,
                "invalid_values": cleaning["invalid_cost_values"],
            },
            "votes_unreadable": cleaning["votes_unreadable"],
            "online_order_unreadable": cleaning["online_order_unreadable"],
            "book_table_unreadable": cleaning["book_table_unreadable"],
            "review_snippets": {"enabled": include_reviews, "parse_failures": raw.review_parse_failures},
        },
        "null_rates": {"raw": _null_rates_raw(raw_frame), "processed": _null_rates_processed(df)},
        "ratings": {
            "rated": int(len(ratings)),
            "unrated_new": int(df["is_new"].sum()),
            "unrated_invalid": int((df["rating"].isna() & ~df["is_new"]).sum()),
            "min": float(ratings.min()) if len(ratings) else None,
            "max": float(ratings.max()) if len(ratings) else None,
            "mean": round(float(ratings.mean()), 3) if len(ratings) else None,
            "median": float(ratings.median()) if len(ratings) else None,
            "histogram": _rating_histogram(ratings),
            "rated_with_zero_votes": int((df["rating"].notna() & (df["votes"] == 0)).sum()),
            "votes_without_rating": int((df["rating"].isna() & (df["votes"] > 0)).sum()),
        },
        "cost_for_two": {
            "with_cost": int(len(costs)),
            "missing": int(df["cost_for_two"].isna().sum()),
            "min": int(costs.min()) if len(costs) else None,
            "max": int(costs.max()) if len(costs) else None,
            "mean": round(float(costs.mean()), 1) if len(costs) else None,
            "percentiles": {
                f"p{p}": float(np.percentile(costs, p)) for p in percentiles
            } if len(costs) else {},
        },
        "budget_bands": budget,
        "locations": {
            "missing_location": int(df["location"].isna().sum()),
            "location_values": _value_counts(df["location"].dropna()),
            "listed_in_city_values": _list_value_counts(df["listed_in_city"]),
        },
        "cuisines": _list_value_counts(df["cuisines"]),
        "rest_types": _list_value_counts(df["rest_type"]),
        "listing_types": _list_value_counts(df["listed_in_type"]),
        "tags": _list_value_counts(df["tags"]),
    }


# --- Writing (P1-48, P1-50) --------------------------------------------------------


def _atomic_write_bytes(path: Path, writer: Callable[[Path], None]) -> None:
    """Write through a temporary file in the same folder, then rename into place."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        if exc.errno == errno.ENOSPC:
            raise IngestError(f"Disk full while writing {path}.") from exc
        raise
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    _atomic_write_bytes(path, lambda tmp: df.to_parquet(tmp, index=False, engine="pyarrow"))


def write_report(report: dict[str, Any], path: Path) -> None:
    text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_bytes(path, lambda tmp: tmp.write_text(text, encoding="utf-8", newline="\n"))


# --- Whole pipeline ----------------------------------------------------------------


@dataclass
class BuildResult:
    parquet_path: Path
    report_path: Path
    report: dict[str, Any]


def build(
    raw_csv: Path,
    out_dir: Path,
    *,
    revision: str,
    low_max: int,
    medium_max: int,
    include_reviews: bool = False,
) -> BuildResult:
    """Read, clean and de-duplicate the raw CSV; write restaurants.parquet and data_report.json."""
    raw = read_raw_csv(raw_csv, include_reviews=include_reviews)
    if raw.rows_loaded == 0:
        raise IngestError(f"{raw_csv} has no data rows. Re-download it with --force.")
    df, stats = data.process(raw.frame, low_max, medium_max)

    ensure_free_space(out_dir, MIN_FREE_BYTES_OUTPUT, "processed files")
    parquet_path = out_dir / "restaurants.parquet"
    report_path = out_dir / "data_report.json"
    write_parquet(df, parquet_path)
    version = data.file_sha256(parquet_path)

    report = build_report(
        raw,
        stats,
        df,
        dataset_version=version,
        revision=revision,
        raw_file_bytes=raw_csv.stat().st_size,
        low_max=low_max,
        medium_max=medium_max,
        include_reviews=include_reviews,
    )
    write_report(report, report_path)
    return BuildResult(parquet_path, report_path, report)
