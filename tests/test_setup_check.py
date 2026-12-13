"""The start-up checks (Phase 6, P6-02, P6-04, P6-06, P6-08): each problem is found and explained."""

from __future__ import annotations

import shutil
import subprocess
from importlib import metadata
from pathlib import Path

import pytest
from helpers import dataset, rest

from recommender import setup_check as sc

ROOT = Path(__file__).resolve().parent.parent
KEY = "gsk_" + "Zy9xW8vU7tS6rQ5pO4nM3lK2jI1h" * 2  # key-shaped, not real
ROWS = [rest(f"Place {i}", "Indiranagar") for i in range(3)]


def status(checks, name):
    (check,) = [c for c in checks if c.name == name]
    return check


# --- Python and packages -----------------------------------------------------------------------


def test_an_old_python_is_a_failure_with_a_fix():
    check = sc.check_python((3, 9, 7))
    assert check.status == "fail" and "3.11" in check.detail and check.fix
    assert sc.check_python((3, 11, 0)).status == "ok"
    assert sc.check_python().status == "ok"  # the interpreter running the tests


def write_project(root: Path, deps: list[str], pins: list[str]) -> Path:
    (root / "pyproject.toml").write_text(
        "[project]\nname = 'x'\nversion = '0'\ndependencies = [" + ", ".join(f"'{d}'" for d in deps) + "]\n", encoding="utf-8"
    )
    (root / "requirements.txt").write_text("\n".join(pins) + "\n", encoding="utf-8")
    return root


def test_installed_packages_at_the_pinned_versions_pass(tmp_path):
    version = metadata.version("pytest")
    root = write_project(tmp_path, [f"pytest>={version}"], [f"pytest=={version}"])
    assert sc.check_packages(root).status == "ok"


def test_a_missing_package_is_a_failure_that_names_it_and_the_fix(tmp_path):
    root = write_project(tmp_path, ["no-such-package-xyz>=1"], ["no-such-package-xyz==1.0"])
    check = sc.check_packages(root)
    assert check.status == "fail" and "no-such-package-xyz" in check.detail
    assert "pip install -r requirements-dev.txt" in check.fix


def test_a_different_version_than_the_tested_one_is_a_warning(tmp_path):
    root = write_project(tmp_path, ["pytest>=1"], ["pytest==0.0.1"])
    check = sc.check_packages(root)
    assert check.status == "warn" and "0.0.1" in check.detail and metadata.version("pytest") in check.detail


def test_a_version_outside_the_allowed_range_is_a_warning(tmp_path):
    root = write_project(tmp_path, ["pytest<1"], [])
    assert sc.check_packages(root).status == "warn"


def test_the_real_project_passes_its_own_package_check():
    assert sc.check_packages(ROOT).status in ("ok", "warn")  # warn if a developer upgraded something


# --- Settings and the key ----------------------------------------------------------------------------


def test_settings_and_key_present():
    checks = sc.check_settings({"GROQ_API_KEY": KEY}, allow_no_key=False)
    assert [c.status for c in checks] == ["ok", "ok"]


def test_a_missing_key_fails_with_a_clear_message_and_how_to_fix_it():  # the plan's "fail fast"
    key = status(sc.check_settings({}, allow_no_key=False), "GROQ_API_KEY")
    assert key.status == "fail"
    assert "not set" in key.detail
    assert ".env" in key.fix and "--no-ai" in key.fix


@pytest.mark.parametrize("env", [{}, {"GROQ_API_KEY": ""}, {"GROQ_API_KEY": "  "}])
def test_running_without_ai_on_purpose_is_only_a_warning(env):
    assert status(sc.check_settings(env, allow_no_key=True), "GROQ_API_KEY").status == "warn"


def test_a_required_key_is_a_failure_even_with_no_ai():
    env = {"REQUIRE_GROQ_API_KEY": "true"}
    key = status(sc.check_settings(env, allow_no_key=True), "GROQ_API_KEY")
    assert key.status == "fail" and "REQUIRE_GROQ_API_KEY" in key.detail


def test_invalid_settings_are_a_failure_that_lists_every_problem():
    (check,) = sc.check_settings({"CANDIDATES_K": "0", "LLM_EFFORT": "max"}, allow_no_key=True)
    assert check.status == "fail" and "CANDIDATES_K" in check.detail and "LLM_EFFORT" in check.detail


def test_the_key_never_appears_in_any_result():
    checks = sc.run_checks(ROOT, {"GROQ_API_KEY": KEY}, dataset_path=ROOT / "missing.parquet")
    assert KEY not in repr(checks)


# --- Dataset ----------------------------------------------------------------------------------------------


def test_a_missing_dataset_says_to_build_it(tmp_path):  # P6-02: a fresh clone has no data
    check = sc.check_dataset({}, tmp_path / "restaurants.parquet")
    assert check.status == "fail" and "build_dataset.py" in check.fix


def test_a_loadable_dataset_passes(monkeypatch):
    monkeypatch.setattr(sc, "load_dataset", lambda path=None: dataset(ROWS))
    check = sc.check_dataset({}, None)
    assert check.status == "ok" and "3 restaurants" in check.detail


def test_a_dataset_built_with_other_budget_limits_fails(monkeypatch):
    built_with_300_700 = dataset([rest("Costs 650", cost=650)])  # "medium" at 300/700, "high" at 250/600
    monkeypatch.setattr(sc, "load_dataset", lambda path=None: built_with_300_700)
    check = sc.check_dataset({"BUDGET_LOW_MAX": "250", "BUDGET_MEDIUM_MAX": "600"}, None)
    assert check.status == "fail" and "budget" in check.detail.lower() and "build_dataset.py" in check.fix


def test_a_damaged_dataset_is_reported_not_raised(monkeypatch):
    def broken(path=None):
        raise OSError("truncated file")

    monkeypatch.setattr(sc, "load_dataset", broken)
    check = sc.check_dataset({}, None)
    assert check.status == "fail" and "OSError" in check.detail and "--force" in check.fix


def test_the_dataset_is_not_checked_against_invalid_settings():
    assert sc.check_dataset({"CANDIDATES_K": "x"}, None).status == "warn"


# --- Git -----------------------------------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_git_check_finds_a_committed_env_file(tmp_path):
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    (tmp_path / ".gitignore").write_text(".env\n.streamlit/secrets.toml\ndata/raw/*\n", encoding="utf-8")
    assert sc.check_git(tmp_path).status == "ok"
    (tmp_path / ".env").write_text("A=1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(tmp_path), "add", "-f", ".env"], check=True)
    check = sc.check_git(tmp_path)
    assert check.status == "fail" and "check_release.py" in check.fix


def test_git_check_is_skipped_outside_a_repository(tmp_path):
    assert sc.check_git(tmp_path).status == "ok"


# --- Together ---------------------------------------------------------------------------------------------


def test_a_fresh_clone_gets_every_problem_in_one_report(tmp_path):
    checks = sc.run_checks(tmp_path, {}, dataset_path=tmp_path / "none.parquet")
    names = [c.name for c in sc.failed(checks)]
    assert "GROQ_API_KEY" in names and "Dataset" in names
    assert all(c.fix for c in sc.failed(checks)), "every failure says how to fix it"


def test_the_script_prints_the_result_and_exits_with_1_when_something_failed(monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import check_setup

    monkeypatch.setattr(check_setup, "prepare_environment", lambda: None)
    monkeypatch.setattr(check_setup, "run_checks", lambda **kw: [
        sc.Check("ok", "Python", "3.12"),
        sc.Check("fail", "GROQ_API_KEY", "is not set", "Copy .env.example to .env"),
    ])
    assert check_setup.main([]) == 1
    out = capsys.readouterr()
    assert "[FAIL] GROQ_API_KEY: is not set" in out.out and "fix: Copy .env.example" in out.out
    assert "Not ready" in out.err

    monkeypatch.setattr(check_setup, "run_checks", lambda **kw: [sc.Check("warn", "GROQ_API_KEY", "is not set")])
    assert check_setup.main(["--no-ai"]) == 0
    assert "Ready." in capsys.readouterr().out
