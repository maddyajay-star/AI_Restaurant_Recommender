"""Tests for settings loading (edge cases P0-01, P0-04, P0-05)."""

import os

import pytest

from recommender.config import (
    DEFAULT_HF_DATASET_REVISION,
    ConfigError,
    MissingCredentialsError,
    check_credentials,
    credential_source,
    load_settings,
    prepare_environment,
)


def test_defaults_when_nothing_set():
    s = load_settings({})
    assert s.llm_model == "openai/gpt-oss-120b"
    assert s.llm_effort == "medium"
    assert s.llm_timeout_seconds == 60.0
    assert s.llm_max_retries == 1
    assert s.candidates_k == 25
    assert s.results_n == 5
    assert (s.budget_low_max, s.budget_medium_max) == (300, 700)
    assert s.rating_prior_votes == 50.0
    assert s.include_review_snippets is False
    assert s.cache_max_entries == 256
    assert s.groq_api_key is None
    assert s.llm_max_completion_tokens == 8000
    assert s.log_free_text is False
    assert s.require_groq_key is False
    assert s.hf_dataset_revision == DEFAULT_HF_DATASET_REVISION


def test_values_are_read_and_trimmed():
    s = load_settings({"CANDIDATES_K": " 15 ", "LLM_EFFORT": "LOW", "INCLUDE_REVIEW_SNIPPETS": "yes"})
    assert s.candidates_k == 15
    assert s.llm_effort == "low"
    assert s.include_review_snippets is True


@pytest.mark.parametrize("value", ["", "   "])
def test_empty_api_key_is_treated_as_unset(value):
    assert load_settings({"GROQ_API_KEY": value}).groq_api_key is None


@pytest.mark.parametrize(
    "env, fragment",
    [
        ({"CANDIDATES_K": "0"}, "CANDIDATES_K"),
        ({"RESULTS_N": "-1"}, "RESULTS_N"),
        ({"CANDIDATES_K": "abc"}, "CANDIDATES_K"),
        ({"RESULTS_N": "30", "CANDIDATES_K": "25"}, "cannot be larger"),
        ({"BUDGET_LOW_MAX": "800", "BUDGET_MEDIUM_MAX": "800"}, "must be smaller"),
        ({"LLM_EFFORT": "extreme"}, "LLM_EFFORT"),
        ({"LLM_EFFORT": "xhigh"}, "LLM_EFFORT"),  # not accepted by gpt-oss models
        ({"LLM_MAX_COMPLETION_TOKENS": "100"}, "LLM_MAX_COMPLETION_TOKENS"),
        ({"RATING_PRIOR_VOTES": "-5"}, "RATING_PRIOR_VOTES"),
        ({"LLM_TIMEOUT_SECONDS": "0"}, "LLM_TIMEOUT_SECONDS"),
        ({"LLM_TIMEOUT_SECONDS": "nan"}, "LLM_TIMEOUT_SECONDS"),
        ({"LLM_MAX_RETRIES": "-1"}, "LLM_MAX_RETRIES"),
        ({"INCLUDE_REVIEW_SNIPPETS": "maybe"}, "INCLUDE_REVIEW_SNIPPETS"),
    ],
)
def test_invalid_values_raise(env, fragment):
    with pytest.raises(ConfigError, match=fragment):
        load_settings(env)


def test_all_problems_reported_together():
    with pytest.raises(ConfigError) as info:
        load_settings({"CANDIDATES_K": "0", "LLM_EFFORT": "extreme", "BUDGET_LOW_MAX": "x"})
    assert len(info.value.problems) == 3


def test_repr_never_shows_api_key():
    s = load_settings({"GROQ_API_KEY": "gsk_secret"})
    assert "gsk_secret" not in repr(s)
    assert "gsk_secret" not in credential_source(s)


def test_prepare_environment_removes_empty_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "  ")
    prepare_environment(tmp_path / "missing.env")
    assert "GROQ_API_KEY" not in os.environ


# --- Fail fast when the key is required (Phase 6, P0-01, P6-04) ---------------------------


def test_a_missing_key_is_fine_by_default():
    settings = load_settings({})
    check_credentials(settings)  # does not raise: the app works with the rule-based ranking
    assert settings.require_groq_key is False


@pytest.mark.parametrize("raw, expected", [("true", True), ("YES", True), ("1", True), ("false", False), ("off", False)])
def test_require_groq_key_is_a_boolean_setting(raw, expected):
    assert load_settings({"REQUIRE_GROQ_API_KEY": raw}).require_groq_key is expected


def test_require_groq_key_rejects_other_values():
    with pytest.raises(ConfigError, match="REQUIRE_GROQ_API_KEY"):
        load_settings({"REQUIRE_GROQ_API_KEY": "sometimes"})


@pytest.mark.parametrize("env", [{}, {"GROQ_API_KEY": ""}, {"GROQ_API_KEY": "   "}])
def test_a_required_key_that_is_missing_stops_start_up_with_a_clear_message(env):
    settings = load_settings({**env, "REQUIRE_GROQ_API_KEY": "true"})
    with pytest.raises(MissingCredentialsError) as caught:
        check_credentials(settings)
    message = str(caught.value)
    assert "GROQ_API_KEY is not set" in message
    assert "REQUIRE_GROQ_API_KEY" in message  # says why it is an error, and how to switch it off
    assert ".env" in message
    assert isinstance(caught.value, ConfigError)  # every start-up path that handles bad settings handles this too


def test_a_required_key_that_is_present_passes_and_is_never_named_in_the_message():
    secret = "gsk_must_not_appear_0123456789"
    check_credentials(load_settings({"REQUIRE_GROQ_API_KEY": "true", "GROQ_API_KEY": secret}))
    with pytest.raises(MissingCredentialsError) as caught:
        check_credentials(load_settings({"REQUIRE_GROQ_API_KEY": "true"}))
    assert secret not in str(caught.value)
