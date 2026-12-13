"""The four demo scenarios (Phase 6, P6-05): each shows what the talk track says it shows.

The unit tests use a small hand-made dataset. The checks against the real data are skipped when
`python scripts/build_dataset.py` has not been run.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from helpers import SETTINGS, FakeRanker, dataset, rest

from recommender.config import RESTAURANTS_PARQUET_PATH
from recommender.demo import DEMO_STEPS, OutageRanker, step_by_key
from recommender.llm import LLMFailure
from recommender.service import recommend

ROOT = Path(__file__).resolve().parent.parent
real_data = pytest.mark.skipif(not RESTAURANTS_PARQUET_PATH.exists(), reason="run scripts/build_dataset.py first")


def test_there_are_four_distinct_steps_in_the_order_of_the_talk_track():
    assert [s.key for s in DEMO_STEPS] == ["normal", "relaxed", "extras", "fallback"]
    assert [s.title.split(".")[0] for s in DEMO_STEPS] == ["1", "2", "3", "4"]
    assert len({s.prefs.model_dump_json() for s in DEMO_STEPS}) == 4
    assert step_by_key("extras").prefs.extras == ["quick_service"]
    with pytest.raises(KeyError):
        step_by_key("nope")


def test_only_the_last_step_simulates_an_outage():
    assert [s.outage for s in DEMO_STEPS] == [None, None, None, "rate_limit"]


def test_the_outage_ranker_fails_like_the_real_service_and_counts_its_calls():
    ranker = OutageRanker("rate_limit")
    with pytest.raises(LLMFailure) as caught:
        ranker.rank("system", "user")
    assert caught.value.reason == "rate_limit" and not caught.value.worth_retrying
    assert ranker.calls == 1


def test_an_outage_still_gives_five_ranked_picks_and_says_why():  # P6-05
    rows = [rest(f"Place {i}", "Indiranagar", rating=4.8 - i * 0.1, votes=300 + i) for i in range(8)]
    keyed = replace(SETTINGS, groq_api_key="gsk_not_a_real_key_for_this_test")
    response = recommend(
        step_by_key("fallback").prefs.model_copy(update={"cuisines": [], "extras": [], "budget": "medium"}),
        dataset=dataset(rows), settings=keyed, ranker=OutageRanker("rate_limit"),
    )
    assert response.status == "ok" and len(response.picks) == 5
    assert response.source == "fallback" and response.fallback_reason == "rate_limit"
    assert [p.restaurant.name for p in response.picks][:2] == ["Place 0", "Place 1"]  # best rated first


# --- Against the real data -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real():
    from recommender.config import load_settings
    from recommender.data import load_dataset

    settings = load_settings({})
    ds = load_dataset()
    ds.check_budget_limits(settings.budget_low_max, settings.budget_medium_max)
    return settings, ds


def offline(real, key: str):
    settings, ds = real
    return recommend(step_by_key(key).prefs, dataset=ds, settings=settings, use_ai=False)


@real_data
def test_step_1_has_five_matching_picks_and_no_relaxation(real):
    response = offline(real, "normal")
    assert response.status == "ok" and len(response.picks) == 5 and response.relaxations == []
    assert all("Italian" in p.restaurant.cuisines and p.restaurant.rating >= 4.0 for p in response.picks)


@real_data
def test_step_2_is_widened_and_marks_the_picks_that_miss_a_limit(real):
    response = offline(real, "relaxed")
    assert {r.kind for r in response.relaxations} >= {"rating", "budget"}
    assert any(p.caveats for p in response.picks)


@real_data
def test_step_3_picks_are_labelled_as_inferred_quick_service(real):
    response = offline(real, "extras")
    assert len(response.picks) == 5
    for pick in response.picks:
        assert any("quick service" in m and "inferred" in m for m in pick.matched_preferences)


@real_data
def test_step_4_falls_back_with_five_picks_and_confirmed_table_booking(real):
    settings, ds = real
    step = step_by_key("fallback")
    keyed = replace(settings, groq_api_key="gsk_not_a_real_key_for_this_test")
    response = recommend(step.prefs, dataset=ds, settings=keyed, ranker=OutageRanker(step.outage))
    assert response.source == "fallback" and response.fallback_reason == "rate_limit"
    assert len(response.picks) == 5
    assert all("table booking" in p.matched_preferences for p in response.picks)


# --- The script ---------------------------------------------------------------------------------------------


@pytest.fixture
def demo_script(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import demo

    rows = [
        *[rest(f"Trattoria {i}", "Koramangala 5th Block", cuisines=["Italian"], cost=500, rating=4.6 - i * 0.05,
               votes=300 + i) for i in range(9)],
        *[rest(f"Tiffin {i}", "Malleshwaram", cuisines=["South Indian"], cost=150, rating=4.7 - i * 0.05,
               votes=500 + i, rest_type=["Quick Bites"]) for i in range(9)],
        *[rest(f"Grill {i}", "Indiranagar", cuisines=["Continental"], cost=1200, rating=4.5 - i * 0.05,
               votes=400 + i) for i in range(9)],
    ]
    monkeypatch.setattr(demo, "prepare_environment", lambda: None)
    monkeypatch.setattr(demo, "load_dataset", lambda: dataset(rows))
    return demo


def test_offline_mode_never_calls_the_ai_and_runs_every_step(demo_script, monkeypatch, capsys):
    monkeypatch.setattr(demo_script, "load_settings", lambda: replace(SETTINGS, groq_api_key="gsk_unused_key_for_this_test"))

    def no_ranker(settings):
        raise AssertionError("the AI must not be called with --offline")

    monkeypatch.setattr("recommender.service._default_ranker", no_ranker)
    assert demo_script.main(["--offline"]) == 0
    out = capsys.readouterr().out
    for title in ("1. A normal search", "2. Too strict", "3. An extra decides", "4. The AI is unavailable"):
        assert title in out
    assert out.count("(offline: the AI is not called)") == 3
    assert "(simulated outage" in out


def test_without_a_key_the_script_says_so_and_still_runs(demo_script, monkeypatch, capsys):
    monkeypatch.setattr(demo_script, "load_settings", lambda: replace(SETTINGS, groq_api_key=None))
    assert demo_script.main(["--step", "normal"]) == 0
    out = capsys.readouterr().out
    assert "GROQ_API_KEY is not set" in out and "1. A normal search" in out and "2. Too strict" not in out


def test_with_a_key_a_failing_ai_call_shows_the_fallback_and_waits_between_calls(demo_script, monkeypatch, capsys):
    keyed = replace(SETTINGS, groq_api_key="gsk_unused_key_for_this_test")
    monkeypatch.setattr(demo_script, "load_settings", lambda: keyed)
    ranker = FakeRanker(*[LLMFailure("rate_limit", "429") for _ in range(3)])
    monkeypatch.setattr("recommender.service._default_ranker", lambda settings: ranker)

    waits = []

    class FakePacer:
        def wait(self):
            waits.append("wait")
            return 0.0

        def used(self, tokens):
            waits.append(f"used {tokens}")

    monkeypatch.setattr(demo_script, "Pacer", FakePacer)
    assert demo_script.main([]) == 0
    out = capsys.readouterr().out
    assert len(ranker.calls) == 3  # steps 1 to 3 asked the AI; step 4 used its own simulated outage
    assert waits.count("wait") == 3
    assert out.count("Source: fallback (rate_limit)") == 4


def test_a_missing_dataset_is_reported_with_the_fix(demo_script, monkeypatch, capsys):
    from recommender.data import DataUnavailableError

    def missing():
        raise DataUnavailableError("Dataset not found")

    monkeypatch.setattr(demo_script, "load_settings", lambda: SETTINGS)
    monkeypatch.setattr(demo_script, "load_dataset", missing)
    assert demo_script.main(["--offline"]) == 1
    assert "build_dataset.py" in capsys.readouterr().err
