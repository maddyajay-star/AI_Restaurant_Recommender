"""Validate the LLM's answer and merge it with dataset facts: Architecture.md section 5.4.

The model returns IDs and prose. Everything shown as a fact (name, cuisines, rating,
cost) and every caveat comes from the dataset, so the model can only choose, order and
explain. Nothing here changes the candidates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .data import normalize_key
from .fallback import explain, template_summary
from .filtering import CuisineMatch, LocationMatch
from .llm import RecommendationResult
from .models import Candidate, Preferences, Recommendation, Restaurant

MAX_EXPLANATION_CHARS = 600  # P3-15
MAX_SUMMARY_CHARS = 900
MAX_MATCHED_PREFERENCES = 8
MAX_MATCHED_CHARS = 60
MIN_VALID_SHARE = 0.5  # at least half the requested picks must survive (P3-12)

_ID_RE = re.compile(r"\br_[0-9a-f]{10}\b")
_RATING_RE = re.compile(r"(?<![\d.,₹])\b([0-5]\.\d)\b(?![\d.]?\d)")
_MONEY_RE = re.compile(r"(?:₹|Rs\.?|INR)\s?(\d[\d,]*)")
# "4.2 ratings" is a rating, not 2 votes (the lookbehind), and "over 1,500 votes" is true of 1,722 votes.
_QUALIFIED = r"(?:(over|more than|above|at least|nearly|almost|under|fewer than|less than|around|about|roughly|approximately)\s+)?"
_VOTES_RE = re.compile(_QUALIFIED + r"(?<![\d.,])(\d[\d,]*)\s+(?:votes|ratings|reviews)\b", re.IGNORECASE)
_AT_LEAST = frozenset({"over", "more than", "above", "at least"})
_AT_MOST = frozenset({"nearly", "almost", "under", "fewer than", "less than"})
APPROXIMATE_SHARE = 0.15  # "about 500 votes" is accepted for 425 to 575
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)")


@dataclass
class MergeOutcome:
    picks: list[Recommendation]
    summary: str
    requested: int
    dropped: int  # unknown, duplicate, extra-branch and beyond-N picks removed
    unknown_ids: int = 0
    duplicate_ids: int = 0
    summary_replaced: bool = False
    template_explanations: int = 0
    wrong_subject: int = 0  # explanations about another candidate, replaced by the template
    summary_named_hidden: bool = False  # the summary named a candidate that is not shown
    number_mismatches: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Enough valid picks survived to use the answer (P3-10, P3-12)."""
        return len(self.picks) >= 1 and len(self.picks) >= self.requested * MIN_VALID_SHARE


def truncate_at_sentence(text: str, limit: int) -> str:
    """Cut to at most `limit` characters at a sentence end, else at a word, adding "…" (P3-15)."""
    if len(text) <= limit:
        return text
    window = text[:limit]
    ends = [m.end() for m in _SENTENCE_END_RE.finditer(window)]
    if ends and ends[-1] >= limit // 3:
        return window[: ends[-1]].rstrip()
    space = window.rfind(" ")
    return (window[:space] if space > 0 else window[: limit - 1]).rstrip(" ,;:-") + "…"


def tidy_text(text: str, names_by_id: dict[str, str]) -> str:
    """Collapse whitespace and replace any restaurant ID the model wrote with its name."""
    text = " ".join(text.split())
    return _ID_RE.sub(lambda m: names_by_id.get(m.group(0), ""), text).strip()


def _number(text: str) -> int:
    return int(text.replace(",", ""))


def budget_amounts(low_max: int, medium_max: int) -> set[int]:
    """The rupee figures that may appear in a text because the budget bands are written with
    them ("up to ₹300", "₹301–700", "over ₹700"). Found in the first live evaluation, where
    the model wrote "within the ₹301–700 range" and 301 was reported as a wrong price."""
    return {low_max, low_max + 1, medium_max}


def find_number_mismatches(text: str, restaurant: Restaurant, allowed_ratings: set[float], allowed_amounts: set[int]) -> list[str]:
    """Ratings, ₹ amounts and vote counts in `text` that are not in the restaurant's record,
    nor one of the user's own limits (P3-16). The text is not changed; callers log these."""
    problems = []
    for match in _RATING_RE.finditer(text):
        value = float(match.group(1))
        if value != restaurant.rating and value not in allowed_ratings:
            problems.append(f"rating {value} (record: {restaurant.rating})")
    amounts = set(allowed_amounts)
    if restaurant.cost_for_two is not None:
        amounts.add(restaurant.cost_for_two)
    for match in _MONEY_RE.finditer(text):
        value = _number(match.group(1))
        if value not in amounts:
            problems.append(f"₹{value} (record: {restaurant.cost_for_two})")
    for match in _VOTES_RE.finditer(text):
        qualifier = (match.group(1) or "").casefold()
        value = _number(match.group(2))
        votes = restaurant.votes
        if qualifier in _AT_LEAST:
            ok = votes >= value
        elif qualifier in _AT_MOST:
            ok = votes <= value
        elif qualifier:
            ok = abs(votes - value) <= APPROXIMATE_SHARE * value
        else:
            ok = value == votes
        if not ok:
            problems.append(f"{qualifier + ' ' if qualifier else ''}{value} votes (record: {votes})")
    return problems


# --- Names of other restaurants (found in the first live evaluation) ----------------------------------
#
# In one live answer, the explanation under the card of "Dock Frost'd" was about "9D Foods" (another
# candidate), with that restaurant's rating and votes, and the summary named 9D Foods too, which was not
# among the picks. The card's facts were right, but the text was about another place.

MIN_NAME_CHARS = 5  # shorter names ("Toit", "Nom") are too likely to be ordinary words

Words = tuple[str, ...]


def name_words(text: str) -> Words:
    return tuple(re.findall(r"[a-z0-9]+", text.casefold()))


def name_index(candidates: list[Candidate]) -> dict[Words, str]:
    """Candidate names as word tuples (punctuation and case ignored) for finding them in text."""
    index: dict[Words, str] = {}
    for c in candidates:
        words = name_words(c.restaurant.name)
        if words and len(" ".join(words)) >= MIN_NAME_CHARS:
            index.setdefault(words, c.restaurant.name)
    return index


def _contains(sentence: Words, name: Words) -> bool:
    n = len(name)
    return any(sentence[i:i + n] == name for i in range(len(sentence) - n + 1))


def _is_part_of(small: Words, big: Words) -> bool:
    return len(small) < len(big) and _contains(big, small)


def names_found(text: str, index: dict[Words, str], *, ignore: set[Words] = frozenset()) -> list[str]:
    """Candidate names in `text`. A name of two or more words counts anywhere. A one-word name counts
    only at the start of a sentence ("Biryani is a dish" must not name a restaurant called Biryani).
    Names that are part of a name in `ignore` (a "Meghana Foods" inside "Meghana Foods Grand") are skipped."""
    sentences = [name_words(s) for s in re.split(r"(?<=[.!?;:])\s+|\s[–—]\s", text) if s.strip()]
    found = []
    for words, display in index.items():
        if words in ignore or any(_is_part_of(words, other) for other in ignore):
            continue
        if any(s[:1] == words if len(words) == 1 else _contains(s, words) for s in sentences):
            found.append(display)
    return found


def names_another(text: str, own_name: str, index: dict[Words, str]) -> list[str]:
    """Other candidates an explanation names when it does not name its own restaurant: it is about someone else."""
    own = name_words(own_name)
    if own and any(_contains(name_words(s), own) for s in re.split(r"(?<=[.!?;:])\s+", text)):
        return []
    return names_found(text, index, ignore={own})


def names_hidden(text: str, shown_names: list[str], index: dict[Words, str]) -> list[str]:
    """Candidates a summary names that are not among the picks shown."""
    return names_found(text, index, ignore={name_words(n) for n in shown_names})


def _clean_matched(items: list[str]) -> list[str]:
    cleaned: dict[str, str] = {}
    for item in items:
        text = " ".join(item.split())[:MAX_MATCHED_CHARS].strip()
        if text:
            cleaned.setdefault(text.casefold(), text)
    return list(cleaned.values())[:MAX_MATCHED_PREFERENCES]


def validate_and_merge(
    result: RecommendationResult,
    candidates: list[Candidate],
    *,
    requested: int,
    prefs: Preferences,
    location: LocationMatch,
    cuisine: CuisineMatch,
    allowed_ratings: set[float] = frozenset(),
    allowed_amounts: set[int] = frozenset(),
) -> MergeOutcome:
    """Drop invalid picks, order and number the rest, and join them to the data.

    Steps, in order (section 5.4): unknown IDs out (exact match only, P3-07); duplicate IDs
    out, keeping the first (P3-08); sort by rank then answer order (P3-11); keep one
    branch per chain unless there aren't enough other picks; keep the first N (P3-09);
    number 1..n; replace the AI summary if anything was dropped (P3-13).
    """
    by_id = {c.restaurant.id: c for c in candidates}
    names_by_id = {i: c.restaurant.name for i, c in by_id.items()}

    seen: set[str] = set()
    valid = []  # (rank, answer order, pick, candidate)
    unknown = duplicate = 0
    for order, pick in enumerate(result.picks):
        candidate = by_id.get(pick.restaurant_id)
        if candidate is None:
            unknown += 1
        elif pick.restaurant_id in seen:
            duplicate += 1
        else:
            seen.add(pick.restaurant_id)
            valid.append((pick.rank, order, pick, candidate))
    valid.sort(key=lambda item: (item[0], item[1]))

    chosen, extra_branches, chains = [], [], set()
    for item in valid:
        key = normalize_key(item[3].restaurant.name)
        if key in chains:
            extra_branches.append(item)
        else:
            chains.add(key)
            chosen.append(item)
    if extra_branches and len(chosen) < requested:  # not enough other picks: allow them back
        fill = extra_branches[: requested - len(chosen)]
        extra_branches = extra_branches[len(fill):]
        chosen = sorted(chosen + fill, key=lambda item: (item[0], item[1]))
    beyond_n = max(0, len(chosen) - requested)
    chosen = chosen[:requested]
    dropped = unknown + duplicate + len(extra_branches) + beyond_n

    index = name_index(candidates)
    picks, templated, wrong_subject, mismatches = [], 0, 0, []
    for number, (_, _, pick, candidate) in enumerate(chosen, start=1):
        text = tidy_text(pick.explanation, names_by_id)
        if text and names_another(text, candidate.restaurant.name, index):
            wrong_subject += 1
            text = ""  # about another restaurant: use the template, which is built from this one's record
        if text:
            text = truncate_at_sentence(text, MAX_EXPLANATION_CHARS)
            mismatches += [
                f"{candidate.restaurant.id}: {problem}"
                for problem in find_number_mismatches(text, candidate.restaurant, set(allowed_ratings), set(allowed_amounts))
            ]
        else:
            text = explain(candidate, cuisine)  # P3-14
            templated += 1
        picks.append(
            Recommendation(
                rank=number,
                restaurant=candidate.restaurant,
                explanation=text,
                matched_preferences=_clean_matched(pick.matched_preferences),
                caveats=list(candidate.caveats),  # from the data, never from the model (P3-18)
            )
        )

    summary = tidy_text(result.summary, names_by_id)
    hidden = bool(summary) and bool(names_hidden(summary, [p.restaurant.name for p in picks], index))
    replaced = dropped > 0 or not summary or hidden
    if replaced:
        summary = template_summary(picks, location, cuisine, prefs, ranked_by="ai")
    else:
        summary = truncate_at_sentence(summary, MAX_SUMMARY_CHARS)

    return MergeOutcome(
        picks=picks,
        summary=summary,
        requested=requested,
        dropped=dropped,
        unknown_ids=unknown,
        duplicate_ids=duplicate,
        summary_replaced=replaced,
        template_explanations=templated,
        wrong_subject=wrong_subject,
        summary_named_hidden=hidden,
        number_mismatches=mismatches,
    )
