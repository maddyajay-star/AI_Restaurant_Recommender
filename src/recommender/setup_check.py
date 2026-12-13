"""Start-up checks: is this machine ready to run the app? (Phase 6, P6-02, P6-04, P6-08)

`run_checks` returns one `Check` per question, each "ok", "warn" or "fail" with a fix. It never
raises for a problem it is meant to find, and never shows the API key. `scripts/check_setup.py`
prints the result and exits with 1 when anything failed, so a missing key, a missing dataset or an
out-of-date install is reported in one clear place, before the app is started.
"""

from __future__ import annotations

import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path

from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from .config import (
    PROJECT_ROOT,
    RESTAURANTS_PARQUET_PATH,
    ConfigError,
    MissingCredentialsError,
    check_credentials,
    load_settings,
)
from .data import DataUnavailableError, load_dataset

MIN_PYTHON = (3, 11)


@dataclass(frozen=True)
class Check:
    status: str  # "ok", "warn" or "fail"
    name: str
    detail: str = ""
    fix: str = ""


def check_python(version: tuple[int, ...] | None = None) -> Check:
    have = tuple(version or sys.version_info[:3])
    text = ".".join(str(n) for n in have)
    need = ".".join(str(n) for n in MIN_PYTHON)
    if have[:2] >= MIN_PYTHON:
        return Check("ok", "Python", f"{text} ({need} or later is needed)")
    return Check("fail", "Python", f"{text}, but {need} or later is needed", f"Install Python {need} or later and create the virtual environment with it.")


def _pins(root: Path) -> dict[str, tuple[str, Requirement]]:
    pins: dict[str, tuple[str, Requirement]] = {}
    file = root / "requirements.txt"
    if not file.exists():
        return pins
    for raw in file.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        try:
            req = Requirement(line)
        except InvalidRequirement:
            continue
        for spec in req.specifier:
            if spec.operator == "==":
                pins[canonicalize_name(req.name)] = (spec.version, req)
    return pins


def check_packages(root: Path) -> Check:
    """Every direct dependency is installed; the installed version is compared with the pinned one."""
    try:
        data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        direct = [Requirement(r) for r in data["project"]["dependencies"]]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return Check("warn", "Packages", "pyproject.toml could not be read, so the packages were not checked")
    pins = _pins(root)
    missing, different = [], []
    for req in direct:
        try:
            installed = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            missing.append(req.name)
            continue
        pinned = pins.get(canonicalize_name(req.name))
        if pinned and pinned[0] != installed:
            different.append(f"{req.name} {installed} (tested: {pinned[0]})")
        elif not req.specifier.contains(installed):
            different.append(f"{req.name} {installed} (needs {req.specifier})")
    fix = 'Run: pip install -r requirements-dev.txt   (or: pip install -e ".[dev]")'
    if missing:
        return Check("fail", "Packages", "not installed: " + ", ".join(missing), fix)
    if different:
        return Check("warn", "Packages", "other versions than the tested ones: " + "; ".join(different), fix)
    return Check("ok", "Packages", f"all {len(direct)} direct dependencies are installed at the tested versions")


def check_settings(env: Mapping[str, str], allow_no_key: bool) -> list[Check]:
    """Settings load, and the key is there (or its absence is deliberate)."""
    try:
        settings = load_settings(env)
    except ConfigError as exc:
        return [Check("fail", "Settings", "; ".join(exc.problems), "Fix the values in .env (see .env.example).")]
    checks = [Check("ok", "Settings", f"valid (model {settings.llm_model}, effort {settings.llm_effort})")]
    try:
        check_credentials(settings)
    except MissingCredentialsError as exc:
        return [*checks, Check("fail", "GROQ_API_KEY", exc.problems[0])]
    if settings.groq_api_key:
        checks.append(Check("ok", "GROQ_API_KEY", "is set (the value is never shown)"))
    elif allow_no_key:
        checks.append(Check("warn", "GROQ_API_KEY", "is not set: results will be ranked by rating, without AI explanations"))
    else:
        checks.append(
            Check(
                "fail",
                "GROQ_API_KEY",
                "is not set, so the app would only use the rule-based ranking",
                "Copy .env.example to .env and set GROQ_API_KEY (https://console.groq.com/keys). "
                "To run without AI on purpose, use: python scripts/check_setup.py --no-ai",
            )
        )
    return checks


def check_dataset(env: Mapping[str, str], path: Path | None = None) -> Check:
    try:
        settings = load_settings(env)
    except ConfigError:
        return Check("warn", "Dataset", "not checked, because the settings are invalid")
    try:
        dataset = load_dataset(path)
        dataset.check_budget_limits(settings.budget_low_max, settings.budget_medium_max)
    except DataUnavailableError as exc:
        return Check("fail", "Dataset", str(exc), "Run: python scripts/build_dataset.py")
    except Exception as exc:  # a damaged file must be reported, not crash the check
        return Check("fail", "Dataset", f"could not be read ({type(exc).__name__})", "Run: python scripts/build_dataset.py --force")
    return Check("ok", "Dataset", f"{len(dataset.frame):,} restaurants, version {dataset.version[:12]}")


def check_git(root: Path) -> Check:
    """No secrets or raw data about to be committed (skipped outside a Git checkout)."""
    from . import release_check

    try:
        findings = release_check.check(root, history=False)
    except release_check.GitUnavailableError:
        return Check("ok", "Git", "not a Git checkout, so the release check was skipped")
    bad = release_check.errors(findings)
    if bad:
        return Check("fail", "Git", f"{len(bad)} problem(s) with secrets or raw data", "Run: python scripts/check_release.py")
    return Check("ok", "Git", ".env, raw data and key-like text are not in what Git would commit")


def run_checks(
    root: Path | None = None,
    env: Mapping[str, str] | None = None,
    *,
    allow_no_key: bool = False,
    dataset_path: Path | None = None,
) -> list[Check]:
    """All checks, in the order a new developer meets them."""
    import os

    root = root or PROJECT_ROOT
    env = os.environ if env is None else env
    checks = [check_python(), check_packages(root)]
    checks += check_settings(env, allow_no_key)
    checks.append(check_dataset(env, dataset_path or RESTAURANTS_PARQUET_PATH))
    checks.append(check_git(root))
    return checks


def failed(checks: list[Check]) -> list[Check]:
    return [c for c in checks if c.status == "fail"]
