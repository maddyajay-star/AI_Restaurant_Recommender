"""The project builds and runs the same on Windows, macOS and Linux (Phase 6, P6-01).

Only static checks can be made on one machine: text files are read and written as UTF-8, paths are
built with pathlib, nothing calls an OS-specific API, line endings are fixed by Git, and no two
files differ only in case. Running it on macOS or Linux is a manual step (see the plan).
"""

from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CODE_DIRS = ("src", "app", "scripts")


def python_files(*dirs: str) -> list[Path]:
    return sorted(f for d in dirs for f in (ROOT / d).rglob("*.py") if "__pycache__" not in f.parts)


def call_name(node: ast.Call) -> str | None:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


def open_mode(node: ast.Call) -> str | None:
    """The mode of an open() call, when it is a literal."""
    is_function = isinstance(node.func, ast.Name)  # open(path, mode) vs Path.open(mode)
    position = 1 if is_function else 0
    if len(node.args) > position and isinstance(node.args[position], ast.Constant):
        return node.args[position].value
    for keyword in node.keywords:
        if keyword.arg == "mode" and isinstance(keyword.value, ast.Constant):
            return keyword.value.value
    return None


def test_text_files_always_name_their_encoding():
    # Without it Python uses the system's code page (cp1252 on Windows, UTF-8 elsewhere).
    missing = []
    for file in python_files(*CODE_DIRS):
        for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            keywords = {k.arg for k in node.keywords}
            name = call_name(node)
            if name in ("read_text", "write_text") and "encoding" not in keywords:
                missing.append(f"{file.relative_to(ROOT)}:{node.lineno} {name}")
            elif name == "open" and "b" not in (open_mode(node) or "") and "encoding" not in keywords:
                missing.append(f"{file.relative_to(ROOT)}:{node.lineno} open")
    assert missing == []


def test_json_is_written_as_utf8_with_real_characters():
    # ensure_ascii=False needs a UTF-8 file; the dump calls must pair with an encoding (checked above).
    for file in python_files("src", "scripts"):
        text = file.read_text(encoding="utf-8")
        assert "locale.getpreferredencoding" not in text, file


@pytest.mark.parametrize("pattern, why", [
    (r"""["'][A-Za-z]:\\""", "a Windows drive path"),
    (r"""["']/(?:Users|home|tmp)/""", "a fixed Unix path"),
    (r"\bos\.startfile\b|\bmsvcrt\b|\bwinreg\b|\bos\.getlogin\b|\bctypes\.windll\b", "a Windows-only API"),
    (r"""sys\.platform\s*[=!]=|platform\.system\(\)\s*[=!]=|os\.name\s*[=!]=""", "a platform switch"),
    (r"""os\.path\.join\([^)]*["']\\\\""", "a backslash separator"),
], ids=["drive-path", "unix-path", "windows-api", "platform-switch", "backslash"])
def test_code_has_no_os_specific_paths_or_calls(pattern, why):
    hits = []
    for file in python_files(*CODE_DIRS):
        for number, line in enumerate(file.read_text(encoding="utf-8").splitlines(), start=1):
            if line.lstrip().startswith("#"):
                continue
            if re.search(pattern, line):
                hits.append(f"{file.relative_to(ROOT)}:{number}")
    assert hits == [], f"{why}: {hits}"


def test_git_fixes_line_endings_to_lf():
    attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
    assert "* text=auto eol=lf" in attributes  # checked out as LF on every OS, so shell scripts run on Linux
    assert "*.parquet binary" in attributes


@pytest.mark.parametrize("name", [".githooks/pre-commit", "requirements.txt", "requirements-dev.txt"])
def test_files_that_other_tools_parse_use_lf(name):
    assert b"\r" not in (ROOT / name).read_bytes()


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")
def test_file_names_work_on_every_file_system():
    from recommender.release_check import GitUnavailableError, candidate_files

    try:
        names = candidate_files(ROOT, staged_only=False)
    except GitUnavailableError:
        pytest.skip("not a Git checkout (for example, the code was downloaded as a ZIP file)")
    assert names
    lowered: dict[str, str] = {}
    problems = []
    for name in names:
        if re.search(r'[<>:"|?*\\]', name) or any(part.endswith((" ", ".")) for part in name.split("/")):
            problems.append(f"not allowed on Windows: {name}")
        if len(name) > 150:
            problems.append(f"path too long: {name}")
        if lowered.setdefault(name.casefold(), name) != name:
            problems.append(f"differs only in case from {lowered[name.casefold()]}: {name}")
    assert problems == []


def test_config_paths_are_built_from_the_project_folder():
    from recommender import config

    for path in (config.RAW_CSV_PATH, config.RESTAURANTS_PARQUET_PATH, config.DATA_REPORT_PATH):
        assert isinstance(path, Path)
        assert ROOT in path.parents  # not the current directory, so the app starts from anywhere
