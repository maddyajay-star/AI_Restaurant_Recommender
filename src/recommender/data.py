"""The Zomato dataset: cleaning rules (Phase 1) and loading the processed file (Phase 2).

The cleaning functions are pure functions on values or DataFrames, so they can be
tested without the 574 MB source file. The pipeline that downloads the CSV, applies
them and writes the outputs lives in `recommender.ingest`. `load_dataset` reads the
processed file once and keeps it in memory for the recommender.

Architecture.md sections 5.1 and 5.3; edge cases P1-12 to P1-50 and P2-35 to P2-39.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import ftfy
import pandas as pd

# --- Column names ---------------------------------------------------------------

# Raw CSV name -> snake_case name used everywhere else (edge case P1-11).
RAW_TO_CLEAN_COLUMNS: dict[str, str] = {
    "name": "name",
    "address": "address",
    "location": "location",
    "listed_in(city)": "listed_in_city",
    "cuisines": "cuisines",
    "approx_cost(for two people)": "cost_for_two",
    "rate": "rate",
    "votes": "votes",
    "rest_type": "rest_type",
    "listed_in(type)": "listed_in_type",
    "dish_liked": "dish_liked",
    "online_order": "online_order",
    "book_table": "book_table",
}
REVIEWS_RAW_COLUMN = "reviews_list"

# List-valued columns of the processed file (edge case P1-50).
LIST_COLUMNS = (
    "listed_in_city",
    "listed_in_type",
    "cuisines",
    "cuisines_lower",
    "rest_type",
    "dish_liked",
    "tags",
    "review_snippets",
)

# Column order of the processed file.
PROCESSED_COLUMNS = (
    "restaurant_id",
    "name",
    "name_key",
    "address",
    "location",
    "listed_in_city",
    "listed_in_type",
    "cuisines",
    "cuisines_lower",
    "cost_for_two",
    "budget_band",
    "rating",
    "is_new",
    "votes",
    "rest_type",
    "dish_liked",
    "online_order",
    "book_table",
    "tags",
    "review_snippets",
)


class DatasetError(RuntimeError):
    """The data cannot be processed safely, e.g. two restaurants share an ID."""


# --- Missing values ---------------------------------------------------------------


def is_missing(value: Any) -> bool:
    """True for None, NaN/NA and blank strings."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):  # list-like values
        return False


# --- Ratings (P1-12 to P1-16) ------------------------------------------------------

RATING_RATED = "rated"
RATING_NEW = "new"
RATING_INVALID = "invalid"

RATING_MIN, RATING_MAX = 1.0, 5.0  # Zomato's scale
_NEW_RATING_VALUES = {"new", "-"}
_RATING_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*(?:/\s*5)?$")


def classify_rating(value: Any) -> tuple[float | None, str]:
    """Return (rating, status), status being "rated", "new" or "invalid".

    "4.1/5", "4.1 /5", " 4/5 " -> rated. "NEW", "-", blank -> new (not yet rated).
    Anything else, including values outside 1.0-5.0, -> invalid. "new" and
    "invalid" both give a rating of None, but are counted apart in the report.
    """
    if is_missing(value):
        return None, RATING_NEW
    if isinstance(value, (int, float)):
        text = str(value)
    else:
        text = str(value).strip()
    if text.lower() in _NEW_RATING_VALUES:
        return None, RATING_NEW
    match = _RATING_RE.match(text)
    if not match:
        return None, RATING_INVALID
    rating = float(match.group(1))
    if not RATING_MIN <= rating <= RATING_MAX:
        return None, RATING_INVALID
    return round(rating, 1), RATING_RATED


def parse_rating(value: Any) -> float | None:
    """`"4.1/5"` -> 4.1; `"NEW"`, `"-"`, blank and unparseable values -> None."""
    return classify_rating(value)[0]


# --- Cost (P1-18 to P1-22) ---------------------------------------------------------

COST_OK = "ok"
COST_MISSING = "missing"
COST_INVALID = "invalid"


def classify_cost(value: Any) -> tuple[int | None, str]:
    """Return (cost, status), status being "ok", "missing" or "invalid".

    "800" -> 800, "1,200" -> 1200, "350.0" -> 350. Zero, negative and
    non-numeric values are invalid.
    """
    if is_missing(value):
        return None, COST_MISSING
    text = str(value).strip().replace(",", "")
    try:
        number = float(text)
    except ValueError:
        return None, COST_INVALID
    if not math.isfinite(number) or number <= 0:
        return None, COST_INVALID
    return int(round(number)), COST_OK


def parse_cost(value: Any) -> int | None:
    """`"1,200"` -> 1200. Missing, zero or non-numeric values -> None."""
    return classify_cost(value)[0]


def parse_votes(value: Any) -> int | None:
    """Vote count as a non-negative int, or None if it cannot be read."""
    if is_missing(value):
        return None
    try:
        number = float(str(value).strip().replace(",", ""))
    except ValueError:
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return int(number)


# --- Booleans (P1-27) --------------------------------------------------------------


def parse_yes_no(value: Any) -> bool | None:
    """`"Yes"` -> True, `"No"` -> False (any case); anything else -> None."""
    if is_missing(value):
        return None
    text = str(value).strip().lower()
    if text == "yes":
        return True
    if text == "no":
        return False
    return None


# --- Text (P1-28, P1-29) -----------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def fix_text(value: Any) -> str | None:
    """Repair encoding damage (`CafÃƒÂ©` -> `Café`) and tidy whitespace.

    Text ftfy cannot repair, and emoji, are kept as they are. Blank -> None.
    """
    if is_missing(value):
        return None
    text = collapse_whitespace(ftfy.fix_text(str(value)))
    return text or None


# --- Lists (P1-23 to P1-26) --------------------------------------------------------


def split_list(value: Any) -> list[str]:
    """Split a comma-separated field into a clean list.

    Items are trimmed and inner whitespace collapsed; empty items are dropped;
    repeats are removed ignoring case, keeping the first one seen. The dataset's
    capitalisation is kept, except that an all-lower-case item is title-cased
    (`"Chinese , thai"` -> `["Chinese", "Thai"]`). Missing -> [].
    """
    if is_missing(value):
        return []
    items: list[str] = []
    seen: set[str] = set()
    for part in str(value).split(","):
        item = collapse_whitespace(part)
        if not item:
            continue
        if item.islower():
            item = item.title()
        key = item.casefold()
        if key not in seen:
            seen.add(key)
            items.append(item)
    return items


# --- Keys and IDs (P1-31 to P1-36) -------------------------------------------------

_EDGE_PUNCTUATION = " \t\n.,;:!?-_'\"()[]{}/\\|"
_SPACE_AROUND_COMMA_RE = re.compile(r"\s*,\s*")


def normalize_key(value: Any) -> str:
    """Normalize text for matching: lower case, whitespace collapsed,
    consistent spacing around commas, punctuation trimmed from both ends."""
    if is_missing(value):
        return ""
    text = collapse_whitespace(str(value)).casefold()
    text = _SPACE_AROUND_COMMA_RE.sub(", ", text)
    return text.strip(_EDGE_PUNCTUATION)


def dedup_key(name: Any, address: Any, location: Any) -> str:
    """De-duplication key: normalized (name, address), or (name, location) when
    the address is missing (P1-35). The prefixes keep the two kinds apart."""
    name_key = normalize_key(name)
    address_key = normalize_key(address)
    if address_key:
        return f"{name_key}|addr:{address_key}"
    return f"{name_key}|loc:{normalize_key(location)}"


def make_restaurant_id(key: str) -> str:
    """Stable ID from the de-duplication key: "r_" plus 10 hex characters.

    40 bits keeps the chance of any collision among ~12,500 restaurants below
    one in ten million; collisions are still checked (P1-36).
    """
    return "r_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]


def check_unique_ids(df: pd.DataFrame) -> None:
    """Raise DatasetError listing every row whose restaurant_id is not unique."""
    dup = df[df["restaurant_id"].duplicated(keep=False)]
    if dup.empty:
        return
    lines = [
        f"  {row.restaurant_id}: {row.name!r} at {row.address!r} ({row.location!r})"
        for row in dup.sort_values("restaurant_id").itertuples()
    ]
    raise DatasetError("Two or more restaurants share an ID:\n" + "\n".join(lines))


# --- Derived fields (P1-38 to P1-41) -----------------------------------------------

BUDGET_BANDS = ("low", "medium", "high")


def budget_band(cost: Any, low_max: int, medium_max: int) -> str | None:
    """low if cost <= low_max, medium if <= medium_max, else high. Missing -> None."""
    if is_missing(cost):
        return None
    if cost <= low_max:
        return "low"
    if cost <= medium_max:
        return "medium"
    return "high"


TAG_ORDER = ("quick_service", "family_dining", "delivers", "table_booking")
QUICK_SERVICE_TYPES = {"quick bites", "food court", "takeaway", "delivery"}
FAMILY_DINING_TYPES = {"casual dining"}
FAMILY_LISTING_TYPES = {"buffet"}


def derive_tags(
    rest_type: Iterable[str],
    listed_in_type: Iterable[str],
    online_order: bool | None,
    book_table: bool | None,
) -> list[str]:
    """Rule-based soft-preference tags (Architecture.md section 5.1 step 5)."""
    types = {t.casefold() for t in rest_type}
    listings = {t.casefold() for t in listed_in_type}
    tags = set()
    if types & QUICK_SERVICE_TYPES:
        tags.add("quick_service")
    if types & FAMILY_DINING_TYPES or any("family" in t for t in types) or listings & FAMILY_LISTING_TYPES:
        tags.add("family_dining")
    if online_order is True:
        tags.add("delivers")
    if book_table is True:
        tags.add("table_booking")
    return [t for t in TAG_ORDER if t in tags]


# --- Review snippets (P1-42 to P1-47) ----------------------------------------------

_RATED_PREFIX_RE = re.compile(r"^\s*RATED\b\s*", re.IGNORECASE)
_QUESTION_RUN_RE = re.compile(r"\?{2,}")


def truncate_at_word(text: str, limit: int) -> str:
    """Cut to at most `limit` characters at the last word boundary, adding "…"."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    space = cut.rfind(" ")
    if space > 0:
        cut = cut[:space]
    return cut.rstrip(" ,.;:-") + "…"


def clean_review(text: Any) -> str:
    """Strip the "RATED" prefix, repair encoding, collapse whitespace and `??` runs."""
    if is_missing(text):
        return ""
    text = _RATED_PREFIX_RE.sub("", str(text))
    text = collapse_whitespace(ftfy.fix_text(text))
    return _QUESTION_RUN_RE.sub("?", text)


def extract_review_snippets(
    value: Any, max_snippets: int = 2, max_chars: int = 200
) -> tuple[list[str], bool]:
    """Return (snippets, parsed_ok) from a raw `reviews_list` value.

    The value is parsed with `ast.literal_eval` only, never `eval`. Review text
    is kept as data, including text that reads like instructions (P1-46).
    """
    if is_missing(value):
        return [], True
    try:
        reviews = ast.literal_eval(str(value))
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return [], False
    if not isinstance(reviews, (list, tuple)):
        return [], False
    snippets: list[str] = []
    for review in reviews:
        if isinstance(review, (list, tuple)) and len(review) >= 2:
            text = review[1]
        elif isinstance(review, str):
            text = review
        else:
            continue
        cleaned = clean_review(text)
        if cleaned:
            snippets.append(truncate_at_word(cleaned, max_chars))
        if len(snippets) >= max_snippets:
            break
    return snippets, True


# --- Frame-level steps -------------------------------------------------------------


def _map_unique(series: pd.Series, func: Callable[[Any], Any]) -> pd.Series:
    """Apply `func` once per distinct value (much faster for repetitive columns)."""
    series = series.astype(object).where(series.notna(), None)  # NaN is a poor dict key
    lookup = {value: func(value) for value in series.drop_duplicates()}
    return pd.Series([lookup[v] for v in series], index=series.index, dtype=object)


def clean_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean every row of a renamed raw frame (one row per CSV row).

    Returns the cleaned frame and counts for the report: rating and cost
    outcomes, repaired text, unreadable booleans and votes, dropped rows.
    """
    df = pd.DataFrame(index=raw.index)
    stats: dict[str, Any] = {}

    names_raw = raw["name"]
    df["name"] = _map_unique(names_raw, fix_text)
    addresses_raw = raw["address"]
    df["address"] = _map_unique(addresses_raw, fix_text)
    df["location"] = _map_unique(raw["location"], fix_text)
    stats["names_repaired"] = _count_repaired(names_raw, df["name"])
    stats["addresses_repaired"] = _count_repaired(addresses_raw, df["address"])

    rating_pairs = _map_unique(raw["rate"], classify_rating)
    df["rating"] = pd.array([p[0] for p in rating_pairs], dtype="Float64")
    rating_status = pd.Series([p[1] for p in rating_pairs], index=raw.index)
    df["is_new"] = rating_status == RATING_NEW
    stats["rating_status_raw_rows"] = _ordered_counts(rating_status, (RATING_RATED, RATING_NEW, RATING_INVALID))
    stats["invalid_rating_values"] = _top_values(raw["rate"][rating_status == RATING_INVALID])

    cost_pairs = _map_unique(raw["cost_for_two"], classify_cost)
    df["cost_for_two"] = pd.array([p[0] for p in cost_pairs], dtype="Int64")
    cost_status = pd.Series([p[1] for p in cost_pairs], index=raw.index)
    stats["cost_status_raw_rows"] = _ordered_counts(cost_status, (COST_OK, COST_MISSING, COST_INVALID))
    stats["invalid_cost_values"] = _top_values(raw["cost_for_two"][cost_status == COST_INVALID])
    stats["costs_with_thousands_separator"] = int(raw["cost_for_two"].astype(str).str.contains(",").sum())

    votes = _map_unique(raw["votes"], parse_votes)
    stats["votes_unreadable"] = int(votes.isna().sum())
    df["votes"] = pd.array([0 if v is None else v for v in votes], dtype="int64")

    for column in ("cuisines", "rest_type", "dish_liked", "listed_in_type", "listed_in_city"):
        df[column] = _map_unique(raw[column], split_list)

    for column in ("online_order", "book_table"):
        parsed = _map_unique(raw[column], parse_yes_no)
        df[column] = pd.array(list(parsed), dtype="boolean")
        stats[f"{column}_unreadable"] = int(parsed.isna().sum())

    if "review_snippets" in raw.columns:
        df["review_snippets"] = raw["review_snippets"]
    else:
        df["review_snippets"] = [[] for _ in range(len(df))]

    no_name = df["name"].isna()
    stats["rows_dropped_no_name"] = int(no_name.sum())
    return df[~no_name].copy(), stats


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collapse duplicate listings of the same restaurant into one row (P1-31 to P1-35).

    The key is normalized (name, address), or (name, location) without an address.
    The row with the most votes is kept; ties go to the higher rating, then the
    earlier row. `listed_in_type` and `listed_in_city` are merged across the group.
    """
    df = df.copy()
    df["_key"] = [dedup_key(n, a, l) for n, a, l in zip(df["name"], df["address"], df["location"])]
    df["_order"] = range(len(df))
    df["_rating_sort"] = df["rating"].astype("float64").fillna(-1.0)

    merged = {
        column: df.groupby("_key", sort=False)[column].agg(_merge_lists)
        for column in ("listed_in_type", "listed_in_city")
    }

    ordered = df.sort_values(
        ["votes", "_rating_sort", "_order"], ascending=[False, False, True], kind="mergesort"
    )
    kept = ordered.drop_duplicates("_key", keep="first").copy()
    for column, values in merged.items():
        kept[column] = kept["_key"].map(values)

    kept["restaurant_id"] = kept["_key"].map(make_restaurant_id)
    kept["name_key"] = kept["name"].map(normalize_key)
    stats = {
        "rows_before": int(len(df)),
        "rows_after": int(len(kept)),
        "duplicates_removed": int(len(df) - len(kept)),
        "keyed_on_location_no_address": int(kept["address"].isna().sum()),
    }
    kept = kept.drop(columns=["_key", "_order", "_rating_sort"])
    return kept.sort_values("restaurant_id", kind="mergesort").reset_index(drop=True), stats


def derive_fields(df: pd.DataFrame, low_max: int, medium_max: int) -> pd.DataFrame:
    """Add budget_band, tags and cuisines_lower, and put columns in their final order."""
    df = df.copy()
    df["budget_band"] = [budget_band(c, low_max, medium_max) for c in df["cost_for_two"]]
    df["tags"] = [
        derive_tags(rt, lt, _optional_bool(oo), _optional_bool(bt))
        for rt, lt, oo, bt in zip(df["rest_type"], df["listed_in_type"], df["online_order"], df["book_table"])
    ]
    df["cuisines_lower"] = [[c.casefold() for c in cs] for cs in df["cuisines"]]
    return df[list(PROCESSED_COLUMNS)]


def process(raw: pd.DataFrame, low_max: int, medium_max: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Full cleaning: clean rows, de-duplicate, derive fields, check IDs."""
    cleaned, clean_stats = clean_rows(raw)
    deduped, dedup_stats = deduplicate(cleaned)
    final = derive_fields(deduped, low_max, medium_max)
    check_unique_ids(final)
    return final, {"cleaning": clean_stats, "deduplication": dedup_stats}


# --- Reading the processed file ----------------------------------------------------


def read_restaurants(path: Path) -> pd.DataFrame:
    """Read the processed Parquet file, with list columns as Python lists."""
    df = pd.read_parquet(path)
    for column in LIST_COLUMNS:
        if column in df.columns:
            df[column] = [list(v) if v is not None else [] for v in df[column]]
    return df


def file_sha256(path: Path, prefix: int = 16) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:prefix]


# --- Place names ---------------------------------------------------------------------

# Names that mean a place outside Bangalore (P1-49, P2-09). Matched as whole words,
# except when followed by "Road": Mysore Road and Old Madras Road are Bangalore areas.
OTHER_CITIES = (
    "delhi", "new delhi", "mumbai", "bombay", "chennai", "madras", "hyderabad", "kolkata",
    "calcutta", "pune", "gurgaon", "gurugram", "noida", "ahmedabad", "jaipur", "kochi",
    "goa", "chandigarh", "lucknow", "mysore", "mysuru", "mangalore", "coimbatore",
)
BANGALORE_NAMES = ("bangalore", "bengaluru")


def _contains_word(text: str, words: Iterable[str], except_before: str | None = None) -> bool:
    tail = rf"(?!\s+{except_before}\b)" if except_before else ""
    return any(re.search(rf"\b{re.escape(w)}\b{tail}", text) for w in words)


def names_other_city(text: str) -> bool:
    """True if `text` names a city other than Bangalore ("New Delhi", but not "Mysore Road")."""
    return _contains_word(text.casefold(), OTHER_CITIES, except_before=r"(?:main\s+)?(?:road|rd)")


def names_bangalore(text: str) -> bool:
    return _contains_word(text.casefold(), BANGALORE_NAMES)


def match_key(text: Any) -> str:
    """Key for matching user input to dataset names: case and spacing ignored (P2-07)."""
    return "" if is_missing(text) else collapse_whitespace(str(text)).casefold()


# --- The loaded dataset (Phase 2) ---------------------------------------------------

# A locality's "areas" are the listed_in(city) areas that list at least this share of
# its restaurants. Restaurants are listed under up to 15 areas, mostly for delivery,
# so taking every area would make "nearby" mean half the city.
LOCALITY_AREA_MIN_SHARE = 0.25


class DataUnavailableError(RuntimeError):
    """The processed dataset is missing, out of date or inconsistent with the settings."""


@dataclass(frozen=True)
class Dataset:
    """The processed restaurants plus lookups built once at load time.

    `frame` is shared by every request and must never be modified (P2-39).
    Columns starting with "_" are matching keys added at load time.
    """

    frame: pd.DataFrame
    version: str
    rating_mean: float  # C in the pre-rank formula: mean over rated restaurants only (P2-35)
    location_names: dict[str, str]  # match key -> display name, localities and areas
    area_keys: frozenset[str]
    locality_areas: dict[str, tuple[str, ...]]  # locality key -> its areas (display names)
    cuisine_names: dict[str, str]  # match key -> display name
    _checked_limits: set[tuple[int, int]] = field(default_factory=set, repr=False, compare=False)

    @classmethod
    def from_frame(cls, frame: pd.DataFrame, version: str | None = None) -> Dataset:
        missing = [c for c in PROCESSED_COLUMNS if c not in frame.columns]
        if missing:
            raise DataUnavailableError(
                "The processed dataset is from an older build (missing columns: "
                + ", ".join(missing)
                + "). Run `python scripts/build_dataset.py` to rebuild it."
            )
        df = frame.reset_index(drop=True).copy()
        if version is None:  # a fingerprint of the content, so different data never shares cache keys
            parts = ("restaurant_id", "rating", "votes", "cost_for_two", "budget_band", "location")
            version = hashlib.sha256("\x1f".join(
                "|".join(map(str, df[c].tolist())) for c in parts).encode("utf-8")).hexdigest()[:16]
        df["_location_key"] = df["location"].map(match_key)
        df["_rating"] = df["rating"].astype("float64").round(1)  # NaN when unrated (P2-20)
        df["_area_keys"] = [frozenset(match_key(a) for a in areas) for areas in df["listed_in_city"]]
        df["_cuisine_keys"] = [frozenset(c) for c in df["cuisines_lower"]]

        names: dict[str, str] = {}
        for name in list(df["location"].dropna()) + [a for areas in df["listed_in_city"] for a in areas]:
            names.setdefault(match_key(name), name)
        area_keys = frozenset(match_key(a) for areas in df["listed_in_city"] for a in areas)

        locality_areas: dict[str, tuple[str, ...]] = {}
        for key, group in df.groupby("_location_key")["listed_in_city"]:
            if not key:
                continue
            counts: dict[str, int] = {}
            for areas in group:
                for area in areas:
                    counts[area] = counts.get(area, 0) + 1
            ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            chosen = [a for a, n in ranked if n / len(group) >= LOCALITY_AREA_MIN_SHARE]
            if not chosen and ranked:
                chosen = [ranked[0][0]]  # always at least the most common area
            locality_areas[key] = tuple(chosen)

        cuisines: dict[str, str] = {}
        for items in df["cuisines"]:
            for c in items:
                cuisines.setdefault(c.casefold(), c)

        rated = df["rating"].dropna().astype(float)
        return cls(
            frame=df,
            version=version,
            rating_mean=float(rated.mean()) if len(rated) else 0.0,
            location_names=dict(sorted(names.items(), key=lambda kv: kv[1].casefold())),
            area_keys=area_keys,
            locality_areas=locality_areas,
            cuisine_names=dict(sorted(cuisines.items(), key=lambda kv: kv[1].casefold())),
        )

    def localities(self) -> list[str]:
        """Every locality and area, each listed once, for the UI dropdown (section 5.2)."""
        return list(self.location_names.values())

    def cuisines(self) -> list[str]:
        return list(self.cuisine_names.values())

    def check_budget_limits(self, low_max: int, medium_max: int) -> None:
        """Stop if the stored budget bands were built with other limits than the settings.
        Checked once per dataset and pair of limits."""
        if (low_max, medium_max) in self._checked_limits:
            return
        df = self.frame
        expected = [budget_band(c, low_max, medium_max) for c in df["cost_for_two"]]
        stored = [None if is_missing(b) else b for b in df["budget_band"]]
        if expected != stored:
            raise DataUnavailableError(
                f"The dataset's budget bands were built with different limits than the current "
                f"settings (BUDGET_LOW_MAX={low_max}, BUDGET_MEDIUM_MAX={medium_max}). "
                "Run `python scripts/build_dataset.py` to rebuild it."
            )
        self._checked_limits.add((low_max, medium_max))


@functools.lru_cache(maxsize=4)
def _load_cached(path: str, mtime_ns: int, size: int) -> Dataset:
    file = Path(path)
    return Dataset.from_frame(read_restaurants(file), version=file_sha256(file))


def load_dataset(path: Path | None = None) -> Dataset:
    """Load the processed dataset once and keep it in memory.

    The cache key includes the file's modification time, so a rebuilt file is picked
    up without restarting. Raises DataUnavailableError if the file is missing (P2-37)
    or from an older build (P2-38).
    """
    from .config import RESTAURANTS_PARQUET_PATH

    file = Path(path or RESTAURANTS_PARQUET_PATH)
    if not file.exists():
        raise DataUnavailableError(
            f"Dataset not found at {file}. Run `python scripts/build_dataset.py` first."
        )
    stat = file.stat()
    return _load_cached(str(file.resolve()), stat.st_mtime_ns, stat.st_size)


# --- Helpers -----------------------------------------------------------------------


def _optional_bool(value: Any) -> bool | None:
    """Plain bool or None from a nullable-boolean cell (which may be numpy.bool_ or pd.NA)."""
    return None if is_missing(value) else bool(value)


def _merge_lists(values: Iterable[list[str]]) -> list[str]:
    merged: dict[str, str] = {}
    for items in values:
        for item in items:
            merged.setdefault(item.casefold(), item)
    return sorted(merged.values(), key=str.casefold)


def _count_repaired(raw: pd.Series, fixed: pd.Series) -> int:
    """Distinct values whose text changed beyond whitespace tidying."""
    pairs = pd.DataFrame({"raw": raw, "fixed": fixed}).drop_duplicates()
    return int(
        sum(
            1
            for r, f in zip(pairs["raw"], pairs["fixed"])
            if f is not None and collapse_whitespace(str(r)) != f
        )
    )


def _ordered_counts(series: pd.Series, keys: Iterable[str]) -> dict[str, int]:
    counts = series.value_counts()
    return {k: int(counts.get(k, 0)) for k in keys}


def _top_values(series: pd.Series, limit: int = 20) -> dict[str, int]:
    counts = series.astype(str).value_counts().head(limit)
    return {str(k): int(v) for k, v in counts.items()}
