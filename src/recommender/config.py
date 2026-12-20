"""Application settings, read from environment variables (and an optional .env file).

Every setting except credentials has a default (Architecture.md section 10).
A setting that is present but invalid is an error, never a silent fallback to
the default (edge case P0-04). All problems are reported together.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_CSV_PATH = RAW_DATA_DIR / "zomato.csv"
RESTAURANTS_PARQUET_PATH = PROCESSED_DATA_DIR / "restaurants.parquet"
DATA_REPORT_PATH = PROCESSED_DATA_DIR / "data_report.json"

HF_DATASET_REPO = "ManikaSaini/zomato-restaurant-recommendation"
HF_DATASET_FILE = "zomato.csv"
# Commit pinned on 2026-12-13 (edge case P1-05). Change it deliberately, then rebuild.
DEFAULT_HF_DATASET_REVISION = "5738e9eda2fad49ad51c6e0ed26e761d9b947133"

# reasoning_effort values that openai/gpt-oss models on Groq accept.
VALID_EFFORTS = ("low", "medium", "high")
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class ConfigError(ValueError):
    """Raised when one or more settings are invalid. The message lists every problem."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Invalid settings:\n" + "\n".join(f"  - {p}" for p in problems))


@dataclass(frozen=True)
class Settings:
    groq_api_key: str | None
    llm_model: str
    llm_effort: str
    llm_timeout_seconds: float
    llm_max_retries: int
    llm_max_completion_tokens: int
    hf_dataset_revision: str
    candidates_k: int
    results_n: int
    budget_low_max: int
    budget_medium_max: int
    rating_prior_votes: float
    include_review_snippets: bool
    cache_max_entries: int
    log_free_text: bool
    require_groq_key: bool = False  # deployments: stop at start-up instead of serving rule-based results
    web_ai_enabled: bool = True  # WEB_AI_ENABLED=false: the web API answers every search from the data, with no AI call
    web_ai_per_hour: int = 5  # AI searches one visitor of the web API gets an hour; after that, rating-ranked results

    def __repr__(self) -> str:  # never print the API key
        key = "set" if self.groq_api_key else "not set"
        return f"Settings(llm_model={self.llm_model!r}, llm_effort={self.llm_effort!r}, api_key={key}, ...)"


def _clean(env: Mapping[str, str], name: str) -> str | None:
    """Return the stripped value, or None when unset or empty/whitespace."""
    value = env.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build Settings from `env` (defaults to os.environ). Raises ConfigError."""
    env = os.environ if env is None else env
    problems: list[str] = []
    invalid: set[str] = set()  # names that already failed, so cross-field rules skip them

    def get_int(name: str, default: int, minimum: int) -> int:
        raw = _clean(env, name)
        if raw is None:
            return default
        try:
            value = int(raw)
        except ValueError:
            problems.append(f"{name}={raw!r} is not a whole number (minimum {minimum}).")
            invalid.add(name)
            return default
        if value < minimum:
            problems.append(f"{name}={value} must be at least {minimum}.")
            invalid.add(name)
        return value

    def get_float(name: str, default: float, minimum: float, inclusive: bool) -> float:
        raw = _clean(env, name)
        if raw is None:
            return default
        try:
            value = float(raw)
        except ValueError:
            problems.append(f"{name}={raw!r} is not a number.")
            return default
        too_small = value < minimum if inclusive else value <= minimum
        if too_small or value != value:  # value != value catches NaN
            bound = f"at least {minimum}" if inclusive else f"greater than {minimum}"
            problems.append(f"{name}={raw} must be {bound}.")
        return value

    def get_bool(name: str, default: bool) -> bool:
        raw = _clean(env, name)
        if raw is None:
            return default
        if raw.lower() in _TRUE:
            return True
        if raw.lower() in _FALSE:
            return False
        problems.append(f"{name}={raw!r} must be true or false.")
        return default

    effort = (_clean(env, "LLM_EFFORT") or "medium").lower()
    if effort not in VALID_EFFORTS:
        problems.append(f"LLM_EFFORT={effort!r} must be one of: {', '.join(VALID_EFFORTS)}.")

    candidates_k = get_int("CANDIDATES_K", 25, minimum=1)
    results_n = get_int("RESULTS_N", 5, minimum=1)
    # Defaults set from the cleaned data's cost distribution in Phase 1 (README, "Budget bands").
    budget_low_max = get_int("BUDGET_LOW_MAX", 300, minimum=1)
    budget_medium_max = get_int("BUDGET_MEDIUM_MAX", 700, minimum=1)

    settings = Settings(
        groq_api_key=_clean(env, "GROQ_API_KEY"),
        llm_model=_clean(env, "LLM_MODEL") or DEFAULT_LLM_MODEL,
        llm_effort=effort,
        llm_timeout_seconds=get_float("LLM_TIMEOUT_SECONDS", 60.0, minimum=0, inclusive=False),
        llm_max_retries=get_int("LLM_MAX_RETRIES", 1, minimum=0),
        llm_max_completion_tokens=get_int("LLM_MAX_COMPLETION_TOKENS", 8000, minimum=500),
        hf_dataset_revision=_clean(env, "HF_DATASET_REVISION") or DEFAULT_HF_DATASET_REVISION,
        candidates_k=candidates_k,
        results_n=results_n,
        budget_low_max=budget_low_max,
        budget_medium_max=budget_medium_max,
        rating_prior_votes=get_float("RATING_PRIOR_VOTES", 50.0, minimum=0, inclusive=True),
        include_review_snippets=get_bool("INCLUDE_REVIEW_SNIPPETS", False),
        cache_max_entries=get_int("CACHE_MAX_ENTRIES", 256, minimum=1),
        log_free_text=get_bool("LOG_FREE_TEXT", False),
        require_groq_key=get_bool("REQUIRE_GROQ_API_KEY", False),
        web_ai_enabled=get_bool("WEB_AI_ENABLED", True),
        web_ai_per_hour=get_int("WEB_AI_PER_HOUR", 5, minimum=0),
    )

    # Cross-field rules, checked only when both values are individually valid.
    if not invalid & {"RESULTS_N", "CANDIDATES_K"} and results_n > candidates_k:
        problems.append(f"RESULTS_N={results_n} cannot be larger than CANDIDATES_K={candidates_k}.")
    if not invalid & {"BUDGET_LOW_MAX", "BUDGET_MEDIUM_MAX"} and budget_low_max >= budget_medium_max:
        problems.append(
            f"BUDGET_LOW_MAX={budget_low_max} must be smaller than BUDGET_MEDIUM_MAX={budget_medium_max}."
        )

    if problems:
        raise ConfigError(problems)
    return settings


class MissingCredentialsError(ConfigError):
    """GROQ_API_KEY is required (REQUIRE_GROQ_API_KEY=true) but not set."""


def check_credentials(settings: Settings) -> None:
    """Fail fast, with a clear message, when the key is required but missing (Phase 6).

    By default a missing key is not an error: the app still works and says its results
    are ranked by rating only (Architecture.md section 7, edge case P0-01). A deployment
    that must never serve unexplained results sets REQUIRE_GROQ_API_KEY=true, and the
    start-up checks (the app and scripts/check_setup.py) call this.
    """
    if settings.require_groq_key and not settings.groq_api_key:
        raise MissingCredentialsError(
            [
                "GROQ_API_KEY is not set, and REQUIRE_GROQ_API_KEY=true says it must be. "
                "Put the key in .env (local) or in the host's secret store (deployed); "
                "see .env.example. To run without AI ranking, remove REQUIRE_GROQ_API_KEY."
            ]
        )


def prepare_environment(dotenv_path: Path | None = None) -> None:
    """Load .env (if present) and tidy credentials before any client is created.

    An empty GROQ_API_KEY is removed from the environment, so it counts as unset
    and the missing key is reported clearly instead of as a failed login (P0-01).
    Values already set in the real environment win over .env. Without an explicit
    path, .env.development.local (written by `vercel env pull` and v0 from the
    project's environment variables) is read too; .env wins over it.
    """
    from dotenv import load_dotenv

    if dotenv_path is not None:
        load_dotenv(dotenv_path, override=False)
    else:
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        load_dotenv(PROJECT_ROOT / ".env.development.local", override=False)
    if "GROQ_API_KEY" in os.environ and not os.environ["GROQ_API_KEY"].strip():
        del os.environ["GROQ_API_KEY"]


# Groq keys look like gsk_ followed by letters and digits. This is a safety net for log text, not a
# way to find keys: the app never puts the key in a message in the first place (P6-04).
_KEY_SHAPE = re.compile(r"gsk_[A-Za-z0-9_\-]{8,}")


def redact(text: str) -> str:
    """`text` with anything shaped like a Groq API key replaced."""
    return _KEY_SHAPE.sub("gsk_[removed]", text)


class RedactingFilter(logging.Filter):
    """Scrubs key-shaped text from a log record: its message and any traceback (P6-04)."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage())
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True


def credential_source(settings: Settings) -> str:
    """Describe which credential will be used, without revealing it (edge case P0-02)."""
    if settings.groq_api_key:
        return "GROQ_API_KEY"
    return "none (GROQ_API_KEY is not set)"
