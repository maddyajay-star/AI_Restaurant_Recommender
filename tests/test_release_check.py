"""The release check (Phase 6, P6-07): no secret or raw data gets committed.

Uses real Git in temporary repositories, so it needs `git` on the PATH (skipped otherwise).
Fake keys are assembled at run time, so this file itself contains nothing key-shaped.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from recommender import release_check as rc

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")

FAKE_GROQ_KEY = "gsk_" + "Ab3dE6gH9jK2mN5pQ8sT1vW4yZ7" * 2  # the shape of a real key, not a real key
GOOD_IGNORE = ".env\n.streamlit/secrets.toml\ndata/raw/*\n!data/raw/.gitkeep\n"


def git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.com", *args],
        capture_output=True, text=True, check=False,
    )


@pytest.fixture
def repo(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    assert git(folder, "init", "-q").returncode == 0
    write(folder, ".gitignore", GOOD_IGNORE)
    return folder


def write(repo: Path, path: str, text: str | bytes) -> None:
    file = repo / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))


def rules(findings, severity="error") -> set[str]:
    return {f.rule for f in findings if f.severity == severity}


def paths(findings) -> set[str]:
    return {f.path for f in findings}


# --- What it accepts --------------------------------------------------------------------


def test_a_clean_project_passes(repo):
    write(repo, "src/app.py", "print('hello')\n")
    write(repo, ".env.example", "GROQ_API_KEY=\nLLM_MODEL=openai/gpt-oss-120b\n")
    write(repo, "data/raw/.gitkeep", "")
    assert rc.errors(rc.check(repo)) == []


@pytest.mark.parametrize("line", ["GROQ_API_KEY=", "GROQ_API_KEY=your_key_here", "GROQ_API_KEY=<paste key>", "GROQ_API_KEY=..."])
def test_placeholders_in_a_template_are_fine(repo, line):
    write(repo, ".env.example", line + "\n")
    assert rc.errors(rc.check(repo)) == []


def test_env_example_is_not_mistaken_for_a_secret_file(repo):
    write(repo, ".env.example", "A=1\n")
    write(repo, "deploy/.env.sample", "A=1\n")
    assert rc.errors(rc.check(repo)) == []


def test_python_code_that_names_the_variable_is_not_an_assignment(repo):
    write(repo, "config.py", 'groq_api_key=_clean(env, "GROQ_API_KEY"),\nKEY = os.environ["GROQ_API_KEY"]\n')
    assert rc.errors(rc.check(repo)) == []


def test_the_allow_marker_skips_a_deliberate_dummy(repo):
    write(repo, "docs.md", f"example: {FAKE_GROQ_KEY}  release-check: allow\n")
    assert rc.errors(rc.check(repo)) == []


def test_binary_files_are_not_scanned_for_text(repo):
    write(repo, "data/blob.parquet", b"PAR1\0\0\0" + FAKE_GROQ_KEY.encode())
    assert rc.errors(rc.check(repo)) == []


# --- What it refuses ----------------------------------------------------------------------


def test_a_force_added_env_file_is_refused(repo):
    write(repo, ".env", "GROQ_API_KEY=\n")
    assert git(repo, "add", "-f", ".env").returncode == 0
    found = rc.errors(rc.check(repo))
    assert ".env" in paths(found) and "must never be committed" in rules(found)


def test_an_env_file_that_git_would_pick_up_is_refused(repo):
    write(repo, ".gitignore", "")  # someone removed the rule
    write(repo, ".env", "SOMETHING=1\n")
    found = rc.errors(rc.check(repo))
    assert ".env" in paths(found)
    assert "is not matched by .gitignore" in rules(found)


@pytest.mark.parametrize("path", [".streamlit/secrets.toml", "deploy/.env.production", "keys/server.pem", "data/raw/zomato.csv"])
def test_other_secret_and_raw_data_paths_are_refused(repo, path):
    write(repo, path, "x\n")
    assert git(repo, "add", "-f", path).returncode == 0
    assert path in paths(rc.errors(rc.check(repo)))


def test_ignore_rules_are_checked_even_when_the_files_do_not_exist(repo):
    write(repo, ".gitignore", "data/raw/*\n")
    found = rc.errors(rc.check(repo))
    assert {".env", ".streamlit/secrets.toml"} <= paths(found)
    assert "data/raw/zomato.csv" not in paths(found)


def test_a_file_that_is_too_large_is_refused_without_being_read(repo, monkeypatch):
    monkeypatch.setattr(rc, "MAX_FILE_BYTES", 1000)
    write(repo, "big.txt", "a" * 2000)
    found = rc.check(repo)
    assert "file is too large to commit" in rules(found)


@pytest.mark.parametrize(
    "secret",
    [
        pytest.param(FAKE_GROQ_KEY, id="groq"),  # ids are named so no key-shaped text lands in test reports
        pytest.param("hf_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6", id="huggingface"),
        pytest.param("ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7", id="github"),
        pytest.param("sk-ant-" + "api03-a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5", id="anthropic-style"),
        pytest.param("AKIA" + "ABCDEFGHIJKLMNOP", id="aws"),
        pytest.param("-----BEGIN " + "RSA PRIVATE KEY-----", id="private-key-block"),
    ],
)
def test_key_shaped_text_is_refused_and_never_echoed(repo, secret):
    write(repo, "notes.py", f"# remember\nvalue = '{secret}'\n")
    found = rc.errors(rc.check(repo))
    assert paths(found) == {"notes.py"}
    assert any("line 2" in f.detail for f in found)
    assert all(secret not in str(f) for f in found)


def test_an_assignment_with_a_real_looking_value_is_refused(repo):
    write(repo, "run.sh", "export GROQ_API_KEY=abcdefgh12345678\n")
    found = rc.errors(rc.check(repo))
    assert "GROQ_API_KEY is set to a value" in rules(found)
    assert all("abcdefgh12345678" not in str(f) for f in found)


def test_the_exact_key_from_your_env_is_found_anywhere(repo):
    odd = "plainvalue_without_a_known_shape_99"
    write(repo, ".env", f"GROQ_API_KEY={odd}\n")
    write(repo, "snippet.py", f"x = '{odd}'\n")
    found = rc.errors(rc.check(repo))
    assert "contains the GROQ_API_KEY from your .env" in rules(found)
    assert all(odd not in str(f) for f in found)
    assert ".env" not in paths(found)  # the ignored .env itself is fine


def test_processed_data_is_only_a_warning(repo):
    write(repo, "data/processed/restaurants.parquet", b"PAR1\0")
    found = rc.check(repo)
    assert rc.errors(found) == []
    assert "processed data is tracked" in rules(found, "warning")


# --- Staged files and history ---------------------------------------------------------------------


def test_staged_mode_reads_the_staged_content_not_the_working_copy(repo):
    write(repo, "a.py", "clean = 1\n")
    git(repo, "add", "a.py")
    write(repo, "a.py", f"key = '{FAKE_GROQ_KEY}'\n")  # changed after staging, not staged
    write(repo, "b.py", f"key = '{FAKE_GROQ_KEY}'\n")  # never staged
    assert rc.errors(rc.check(repo, staged_only=True)) == []
    git(repo, "add", "a.py")
    assert paths(rc.errors(rc.check(repo, staged_only=True))) == {"a.py"}
    assert {"a.py", "b.py"} <= paths(rc.errors(rc.check(repo)))


def test_a_key_that_was_committed_and_deleted_is_still_reported(repo):
    write(repo, "a.py", f"key = '{FAKE_GROQ_KEY}'\n")
    git(repo, "add", "-A")
    assert git(repo, "commit", "-q", "-m", "oops").returncode == 0
    write(repo, "a.py", "key = None\n")
    git(repo, "commit", "-q", "-am", "remove it")
    found = rc.errors(rc.check(repo))
    assert "a past commit contains a key-like string" in rules(found)
    assert rc.errors(rc.check(repo, history=False)) == []  # the current files are clean


def test_an_env_file_that_was_committed_and_deleted_is_still_reported(repo):
    write(repo, ".env", "A=1\n")
    git(repo, "add", "-f", ".env")
    git(repo, "commit", "-q", "-m", "oops")
    git(repo, "rm", "-q", "--cached", ".env")
    git(repo, "commit", "-q", "-m", "untrack")
    found = rc.errors(rc.check(repo))
    assert ".env" in paths(found) and "was committed in the past (history)" in rules(found)


def test_a_project_with_no_commits_has_no_history_to_check(repo):
    write(repo, "a.py", "x = 1\n")
    assert rc.check(repo) == []


def test_a_folder_that_is_not_a_repository_is_reported(tmp_path):
    with pytest.raises(rc.GitUnavailableError):
        rc.check(tmp_path)


# --- The pre-commit hook ----------------------------------------------------------------------------


def _install_hook(repo: Path) -> dict[str, str]:
    for name in ("scripts/check_release.py", "src/recommender/__init__.py", "src/recommender/release_check.py"):
        write(repo, name, (ROOT / name).read_bytes())
    write(repo, ".githooks/pre-commit", (ROOT / ".githooks" / "pre-commit").read_bytes())
    git(repo, "config", "core.hooksPath", ".githooks")
    (repo / ".githooks" / "pre-commit").chmod(0o755)
    import os

    return {**os.environ, "RECOMMENDER_PYTHON": Path(sys.executable).as_posix()}


def test_the_hook_blocks_a_commit_with_a_secret_and_allows_a_clean_one(repo):
    env = _install_hook(repo)

    def commit(message: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@example.com", "commit", "-q", "-m", message],
            capture_output=True, text=True, env=env, check=False,
        )

    write(repo, "ok.py", "x = 1\n")
    git(repo, "add", "-A")
    assert commit("clean").returncode == 0

    write(repo, "bad.py", f"key = '{FAKE_GROQ_KEY}'\n")
    git(repo, "add", "bad.py")
    blocked = commit("with a key")
    assert blocked.returncode != 0
    assert "Release check FAILED" in blocked.stderr
    assert FAKE_GROQ_KEY not in blocked.stdout + blocked.stderr
    assert git(repo, "log", "--oneline").stdout.count("\n") == 1  # only the clean commit exists


def test_the_script_works_from_the_command_line_without_the_package_installed(repo):
    _install_hook(repo)
    write(repo, "x.py", "x = 1\n")
    git(repo, "add", "-A")
    done = subprocess.run([sys.executable, "-I", str(repo / "scripts" / "check_release.py"), "--root", str(repo)],
                          capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert "Release check passed" in done.stdout
    write(repo, "y.py", f"k = '{FAKE_GROQ_KEY}'\n")
    done = subprocess.run([sys.executable, "-I", str(repo / "scripts" / "check_release.py"), "--root", str(repo)],
                          capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert FAKE_GROQ_KEY not in done.stdout + done.stderr
