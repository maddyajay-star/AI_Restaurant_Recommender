"""Hard filters, relaxation and pre-ranking: Architecture.md section 5.3, steps 1-3.

Nothing here changes the shared DataFrame: every request works on boolean masks
and its own small frames (P2-39).
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
import pandas as pd

from .data import Dataset, is_missing, match_key, names_other_city
from .models import (
    ANYWHERE,
    EXTRA_TO_TAG,
    Candidate,
    Preferences,
    Relaxation,
    Restaurant,
    budget_range,
)

MIN_CANDIDATES = 8  # relax while fewer than this pass (P2-23)
RATING_STEP = 0.3
MAX_RATING_STEPS = 2
EXTRAS_BOOST_PER_TAG = 0.1  # added to the 1-5 score for each requested extra the place has
EXTRAS_BOOST_CAP = 0.2  # so tags can never lift a much lower-rated place (P2-34)
MAX_BRANCHES_PER_CHAIN = 2  # among the candidates (P2-33)
LOCATION_SUGGESTIONS = 3
CUISINE_SUGGESTIONS = 5

ANYWHERE_ALIASES = frozenset(
    match_key(a)
    for a in (
        ANYWHERE, "anywhere", "anywhere in bengaluru", "any", "all", "all of bangalore",
        "bangalore", "bengaluru", "bangalore city", "bengaluru city", "banglore",
    )
)
NEXT_BAND = {"low": "medium", "medium": "high", "high": None}


# --- Location (P2-07 to P2-12) -------------------------------------------------------

LocationKind = Literal["anywhere", "locality", "area", "other_city", "unknown"]


@dataclass(frozen=True)
class LocationMatch:
    kind: LocationKind
    query: str
    name: str | None = None  # display name of the matched locality or area
    widen_to: tuple[str, ...] = ()  # the areas a locality belongs to (relaxation step 3)
    suggestions: tuple[str, ...] = ()

    @property
    def found(self) -> bool:
        return self.kind in ("anywhere", "locality", "area")

    def label(self) -> str:
        return "anywhere in Bangalore" if self.kind == "anywhere" else f"in {self.name}"


def resolve_location(text: str, dataset: Dataset) -> LocationMatch:
    """Case-insensitive exact match on a locality or area. No substring matching."""
    key = match_key(text)
    if key in ANYWHERE_ALIASES:
        return LocationMatch("anywhere", text, ANYWHERE)
    if key in dataset.location_names:
        name = dataset.location_names[key]
        if key in dataset.area_keys:
            return LocationMatch("area", text, name)
        areas = tuple(a for a in dataset.locality_areas.get(key, ()) if match_key(a) != key)
        return LocationMatch("locality", text, name, widen_to=areas)
    if names_other_city(key):
        return LocationMatch("other_city", text)
    return LocationMatch("unknown", text, suggestions=tuple(suggest(key, dataset.location_names, LOCATION_SUGGESTIONS)))


def suggest(key: str, names: dict[str, str], limit: int) -> list[str]:
    """Closest names for an unknown entry: whole-word containment first, then spelling."""
    if not key:
        return []

    def has_word(haystack: str, needle: str) -> bool:
        return bool(re.search(rf"(?<!\w){re.escape(needle)}(?!\w)", haystack))

    contained = sorted(
        (k for k in names if has_word(key, k) or has_word(k, key)),
        key=lambda k: (abs(len(k) - len(key)), k),
    )
    # With whole-word matches in hand, only add near-identical spellings ("HBR Layout"
    # for "HSR Layout"), not loose ones ("Iranian" for "Indian").
    close = difflib.get_close_matches(key, list(names), n=limit, cutoff=0.8 if contained else 0.6)
    ordered = list(dict.fromkeys(contained + close))
    return [names[k] for k in ordered[:limit]]


# --- Cuisine (P2-13 to P2-18) --------------------------------------------------------


@dataclass(frozen=True)
class CuisineMatch:
    names: tuple[str, ...]  # display names, as in the dataset
    unknown: tuple[str, ...] = ()
    suggestions: tuple[str, ...] = ()
    filter_all: bool = False  # True when every cuisine was chosen: no filter (P2-18)

    @property
    def keys(self) -> frozenset[str]:
        return frozenset(n.casefold() for n in self.names)

    def label(self) -> str:
        return _join(list(self.names), "or") if self.names and not self.filter_all else ""


def resolve_cuisines(cuisines: list[str], dataset: Dataset) -> CuisineMatch:
    """Exact, case-insensitive cuisine names. Unknown names get suggestions (P2-15, P2-17)."""
    names, unknown, suggestions = [], [], []
    for cuisine in cuisines:
        key = match_key(cuisine)
        if key in dataset.cuisine_names:
            names.append(dataset.cuisine_names[key])
        else:
            unknown.append(cuisine)
            suggestions.extend(suggest(key, dataset.cuisine_names, CUISINE_SUGGESTIONS))
    every = bool(names) and len(set(names)) == len(dataset.cuisine_names)
    return CuisineMatch(tuple(names), tuple(unknown), tuple(dict.fromkeys(suggestions)), every)


# --- Filtering and relaxation (section 5.3 steps 1-2) --------------------------------


@dataclass(frozen=True)
class Limits:
    min_rating: float
    bands: tuple[str, ...]
    widened: bool = False  # location widened to the locality's areas


@dataclass
class Selection:
    candidates: list[Candidate]
    relaxations: list[Relaxation]
    matched: int  # restaurants passing the final limits, before the chain limit and K
    limits: Limits


class _Filter:
    """Precomputed masks for one request; combines them for any set of limits."""

    def __init__(self, prefs: Preferences, location: LocationMatch, cuisine: CuisineMatch, dataset: Dataset):
        df = dataset.frame
        self.df = df
        self.prefs = prefs
        self.location = location
        self.rating = df["_rating"].to_numpy(dtype=float)
        self.rated = ~np.isnan(self.rating)
        self.band = df["budget_band"].astype(object).where(df["budget_band"].notna(), None).to_numpy()

        if location.kind == "anywhere":
            self.loc_original = np.ones(len(df), dtype=bool)
            self.loc_widened = self.located_original = self.located_widened = self.loc_original
            self.wide_keys: frozenset[str] = frozenset()
        else:
            own = {match_key(location.name)}
            self.wide_keys = frozenset(own | {match_key(a) for a in location.widen_to})
            self.loc_original = self._location_mask(own)
            self.loc_widened = self._location_mask(set(self.wide_keys)) if location.widen_to else self.loc_original
            # Located there by the restaurant's own locality, not just listed under the area
            # (many restaurants are listed under areas they only deliver to).
            self.located_original = df["_location_key"].isin(own).to_numpy()
            self.located_widened = df["_location_key"].isin(self.wide_keys).to_numpy()

        if cuisine.names and not cuisine.filter_all:
            wanted = cuisine.keys
            self.cuisine = np.fromiter((not wanted.isdisjoint(c) for c in df["_cuisine_keys"]), bool, len(df))
        else:
            self.cuisine = np.ones(len(df), dtype=bool)

    def _location_mask(self, keys: set[str]) -> np.ndarray:
        locs = self.df["_location_key"].isin(keys).to_numpy()
        areas = np.fromiter((not keys.isdisjoint(a) for a in self.df["_area_keys"]), bool, len(self.df))
        return locs | areas  # each restaurant counted once (P2-11)

    def rating_mask(self, min_rating: float) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            passes = self.rated & (self.rating >= min_rating - 1e-9)
        if self.prefs.include_unrated:
            passes |= ~self.rated  # P2-21: unrated pass whatever the minimum
        return passes

    def band_mask(self, bands: tuple[str, ...]) -> np.ndarray:
        return np.isin(self.band, list(bands))  # a missing cost fails every band (P1-39)

    def mask(self, limits: Limits, *, use_cuisine: bool = True, location: bool = True) -> np.ndarray:
        result = self.rating_mask(limits.min_rating) & self.band_mask(limits.bands)
        if location:
            result &= self.loc_widened if limits.widened else self.loc_original
        if use_cuisine:
            result &= self.cuisine
        return result

    def count(self, limits: Limits) -> int:
        return int(self.mask(limits).sum())


def _relax_step(kind: str, limits: Limits, location: LocationMatch) -> Limits | None:
    """Apply one relaxation step, or return None if it does not apply."""
    if kind == "rating":
        if limits.min_rating <= 0:
            return None
        return replace(limits, min_rating=max(0.0, round(limits.min_rating - RATING_STEP, 1)))  # P2-25
    if kind == "budget":
        nxt = NEXT_BAND[limits.bands[-1]]
        return None if nxt is None else replace(limits, bands=limits.bands + (nxt,))  # P2-26
    if kind == "location":
        if location.kind != "locality" or not location.widen_to or limits.widened:
            return None  # P2-27
        return replace(limits, widened=True)
    raise ValueError(kind)


RELAXATION_ORDER = ("rating",) * MAX_RATING_STEPS + ("budget", "location")


def relax(original: Limits, filt: _Filter, location: LocationMatch) -> Limits:
    """Relax in the fixed order until at least MIN_CANDIDATES pass, then undo any step
    that turned out not to be needed.

    The undo pass matters because the steps are cumulative: a query that only needed a
    wider area would otherwise also keep the lower rating and the higher budget tried
    before it. Steps are undone from the least welcome (area) to the most (rating).
    """
    limits = original
    if filt.count(limits) >= MIN_CANDIDATES:
        return limits
    for kind in RELAXATION_ORDER:
        stepped = _relax_step(kind, limits, location)
        if stepped is None:
            continue
        limits = stepped
        if filt.count(limits) >= MIN_CANDIDATES:  # P2-24: stop as soon as there are enough
            break

    target = min(MIN_CANDIDATES, filt.count(limits))
    if target == 0:
        return limits
    undo: list[Limits] = []
    if limits.widened:
        undo.append(replace(limits, widened=False))
    if limits.bands != original.bands:
        undo.append(replace(limits, bands=original.bands))
    for attempt in undo:
        if filt.count(attempt) >= target:
            limits = attempt
    if limits.min_rating < original.min_rating:
        for rating in _ratings_between(limits.min_rating, original.min_rating):
            attempt = replace(limits, min_rating=rating)
            if filt.count(attempt) >= target:
                limits = attempt
                break
    return limits


def _ratings_between(relaxed: float, original: float) -> list[float]:
    """Rating limits to try when undoing, from the original down (excluding `relaxed`)."""
    values, value = [], original
    while value > relaxed + 1e-9:
        values.append(value)
        value = max(0.0, round(value - RATING_STEP, 1))
    return values


def describe_relaxations(
    original: Limits, final: Limits, prefs: Preferences, location: LocationMatch, low_max: int, medium_max: int
) -> list[Relaxation]:
    relaxations = []
    if final.min_rating < original.min_rating:
        relaxations.append(
            Relaxation(
                kind="rating",
                original=f"{original.min_rating:.1f}",
                relaxed=f"{final.min_rating:.1f}",
                message=f"Minimum rating lowered from {original.min_rating:.1f} to {final.min_rating:.1f}",
            )
        )
    if final.bands != original.bands:
        added = [b for b in final.bands if b not in original.bands]
        ranges = ", ".join(f"{b} ({budget_range(b, low_max, medium_max)})" for b in added)
        relaxations.append(
            Relaxation(
                kind="budget",
                original=prefs.budget,
                relaxed=final.bands[-1],
                message=f"Budget widened from {prefs.budget} to include {ranges}",
            )
        )
    if final.widened and not original.widened:
        relaxations.append(
            Relaxation(
                kind="location",
                original=location.name or "",
                relaxed=", ".join(location.widen_to),
                message=f"Search widened from {location.name} to nearby areas: {', '.join(location.widen_to)}",
            )
        )
    return relaxations


# --- Pre-ranking (section 5.3 step 3) ------------------------------------------------


def vote_weighted(rating: np.ndarray, votes: np.ndarray, prior_votes: float, mean: float) -> np.ndarray:
    """score = v/(v+m)*R + m/(v+m)*C; NaN where unrated."""
    v = votes.astype(float)
    total = v + prior_votes
    with np.errstate(invalid="ignore", divide="ignore"):
        weighted = (v * rating + prior_votes * mean) / total
    return np.where(total > 0, weighted, rating)


def extras_boost(matched: np.ndarray) -> np.ndarray:
    return np.minimum(matched * EXTRAS_BOOST_PER_TAG, EXTRAS_BOOST_CAP)


def select_candidates(
    prefs: Preferences,
    location: LocationMatch,
    cuisine: CuisineMatch,
    dataset: Dataset,
    *,
    candidates_k: int,
    results_n: int,
    prior_votes: float,
    low_max: int,
    medium_max: int,
) -> Selection:
    """Filter, relax if needed, score, apply the chain limit and keep the top K."""
    filt = _Filter(prefs, location, cuisine, dataset)
    original = Limits(min_rating=prefs.min_rating, bands=(prefs.budget,))
    final = relax(original, filt, location)
    relaxations = describe_relaxations(original, final, prefs, location, low_max, medium_max)

    passing = filt.mask(final)
    matched = int(passing.sum())
    if matched == 0:
        return Selection([], relaxations, 0, final)

    idx = np.flatnonzero(passing)
    df = dataset.frame
    wanted_tags = [EXTRA_TO_TAG[e] for e in prefs.extras]
    tags = df["tags"].to_numpy()[idx]
    matched_tags = np.array([sum(t in row for t in wanted_tags) for row in tags], dtype=float)

    rating = filt.rating[idx]
    score = vote_weighted(rating, df["votes"].to_numpy()[idx], prior_votes, dataset.rating_mean)
    score = score + extras_boost(matched_tags)
    unrated = np.isnan(rating)

    meets_rating = (filt.rated[idx] & (rating >= original.min_rating - 1e-9)) | unrated
    meets_band = filt.band_mask(original.bands)[idx]
    meets_location = filt.loc_original[idx]
    relaxed = ~(meets_rating & meets_band & meets_location)
    located = (filt.located_widened if final.widened else filt.located_original)[idx]

    order = pd.DataFrame(
        {
            "pos": idx,
            "unrated": unrated,  # rated first (P2-21)
            "relaxed": relaxed,  # exact matches before relaxed ones
            "listed_only": ~located,  # located in the place before only listed under it
            "sort_score": np.where(unrated, extras_boost(matched_tags), score),
            "votes": df["votes"].to_numpy()[idx],
            "name": df["name_key"].astype(str).to_numpy()[idx],
            "id": df["restaurant_id"].astype(str).to_numpy()[idx],
        }
    ).sort_values(
        ["unrated", "relaxed", "listed_only", "sort_score", "votes", "name", "id"],
        ascending=[True, True, True, False, False, True, True],
        kind="mergesort",
    )  # ties: votes, then name, then ID (P2-31)

    chosen = limit_chains(list(order["pos"]), df["name_key"].to_numpy(), candidates_k, results_n)
    position = {pos: i for i, pos in enumerate(idx)}
    candidates = []
    for pos in chosen:
        i = position[pos]
        row = df.iloc[pos]
        restaurant = restaurant_from_row(row)
        candidates.append(
            Candidate(
                restaurant=restaurant,
                score=None if unrated[i] else round(float(score[i]), 4),
                matched_extras=[e for e in prefs.extras if EXTRA_TO_TAG[e] in restaurant.tags],
                caveats=caveats_for(
                    restaurant, bool(meets_rating[i]), bool(meets_band[i]), bool(meets_location[i]),
                    prefs, location, low_max, medium_max, nearby_keys=filt.wide_keys,
                ),
                missed_limits=[
                    kind
                    for kind, ok in (("rating", meets_rating[i]), ("budget", meets_band[i]), ("location", meets_location[i]))
                    if not ok
                ],
            )
        )
    return Selection(candidates, relaxations, matched, final)


def limit_chains(ordered: list[int], chain_keys: np.ndarray, k: int, n: int) -> list[int]:
    """Keep at most MAX_BRANCHES_PER_CHAIN of one chain among the top K (P2-33).

    Extra branches are added back only when there would otherwise be fewer than N
    candidates, so a search where one chain is nearly all there is still gets results.
    """
    kept, skipped, per_chain = [], [], {}
    for pos in ordered:
        key = chain_keys[pos]
        if per_chain.get(key, 0) < MAX_BRANCHES_PER_CHAIN:
            per_chain[key] = per_chain.get(key, 0) + 1
            kept.append(pos)
            if len(kept) == k:
                break
        else:
            skipped.append(pos)
    if len(kept) < n and skipped:
        rank = {pos: i for i, pos in enumerate(ordered)}
        kept = sorted(kept + skipped[: n - len(kept)], key=rank.__getitem__)
    return kept


def caveats_for(
    restaurant: Restaurant,
    meets_rating: bool,
    meets_band: bool,
    meets_location: bool,
    prefs: Preferences,
    location: LocationMatch,
    low_max: int,
    medium_max: int,
    nearby_keys: frozenset[str] = frozenset(),
) -> list[str]:
    """One caveat per original limit the restaurant misses (P2-30)."""
    caveats = []
    if not meets_rating and restaurant.rating is not None:
        caveats.append(f"Rated {restaurant.rating:.1f}, below your {prefs.min_rating:.1f} minimum")
    if not meets_band:
        cost = f"₹{restaurant.cost_for_two:,} for two" if restaurant.cost_for_two else "Cost"
        caveats.append(
            f"{cost}, above your {prefs.budget} budget ({budget_range(prefs.budget, low_max, medium_max)})"
        )
    if not meets_location:
        if restaurant.location and match_key(restaurant.location) in nearby_keys:
            caveats.append(f"In {restaurant.location}, near {location.name}")
        else:
            area = next((a for a in restaurant.areas if match_key(a) in nearby_keys), None)
            where = f"In {restaurant.location}" if restaurant.location else "Location not listed"
            caveats.append(f"{where}; listed under {area} on Zomato" if area else f"{where}, outside {location.name}")
    return caveats


# --- Rows to models ------------------------------------------------------------------


def _opt(value):
    return None if is_missing(value) else value


def restaurant_from_row(row: pd.Series) -> Restaurant:
    cost = _opt(row["cost_for_two"])
    rating = _opt(row["rating"])
    online, book = _opt(row["online_order"]), _opt(row["book_table"])
    return Restaurant(
        id=str(row["restaurant_id"]),
        name=str(row["name"]),
        address=_opt(row["address"]),
        location=_opt(row["location"]),
        areas=list(row["listed_in_city"]),
        listing_types=list(row["listed_in_type"]),
        cuisines=list(row["cuisines"]),
        cost_for_two=None if cost is None else int(cost),
        budget_band=_opt(row["budget_band"]),
        rating=None if rating is None else round(float(rating), 1),
        votes=int(row["votes"]),
        is_new=bool(row["is_new"]),
        rest_type=list(row["rest_type"]),
        dish_liked=list(row["dish_liked"]),
        online_order=None if online is None else bool(online),
        book_table=None if book is None else bool(book),
        tags=list(row["tags"]),
        review_snippets=list(row["review_snippets"]),
    )


# --- "No matches" help (P2-16, P2-29) ------------------------------------------------


def no_match_suggestions(
    prefs: Preferences, location: LocationMatch, cuisine: CuisineMatch, dataset: Dataset, final: Limits
) -> list[str]:
    """Which constraint to loosen, based on what would actually return results."""
    filt = _Filter(prefs, location, cuisine, dataset)
    suggestions = []
    if cuisine.names:
        nearby = filt.mask(final, use_cuisine=False)
        counts: dict[str, int] = {}
        for items in dataset.frame["cuisines"].to_numpy()[nearby]:
            for c in items:
                counts[c] = counts.get(c, 0) + 1
        top = [c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]
        if top:
            suggestions.append(f"Try another cuisine. Most common {location.label()}: {', '.join(top)}")
    if location.kind != "anywhere":
        anywhere = int(filt.mask(final, location=False).sum())
        if anywhere:
            suggestions.append(f"Choose \"{ANYWHERE}\": {anywhere} match{'es' if anywhere != 1 else ''} across the city")
    if not prefs.include_unrated:
        unrated_filt = _Filter(prefs.model_copy(update={"include_unrated": True}), location, cuisine, dataset)
        extra = int(unrated_filt.mask(final).sum())
        if extra:
            suggestions.append(f"Include unrated restaurants: {extra} new place{'s' if extra != 1 else ''} match")
    if not suggestions:
        suggestions.append("Try a lower minimum rating, a higher budget or another area")
    return suggestions


def _join(items: list[str], word: str = "and") -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {word} " + items[-1]
