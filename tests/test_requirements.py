"""Pinned dependencies (Phase 6, P6-06): a fresh install gets the versions the tests ran with."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def pins(filename: str) -> dict[str, Requirement]:
    """The `name==version` lines of a requirements file, by canonical name."""
    found: dict[str, Requirement] = {}
    for raw in (ROOT / filename).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith(("-r ", "-e ")):
            continue
        req = Requirement(line)
        found[canonicalize_name(req.name)] = req
    return found


def only_version(req: Requirement) -> str:
    (spec,) = req.specifier  # exactly one specifier
    assert spec.operator == "==", f"{req.name} is not pinned with =="
    return spec.version


RUNTIME = pins("requirements.txt")
DEV = pins("requirements-dev.txt")


@pytest.mark.parametrize("filename", ["requirements.txt", "requirements-dev.txt"])
def test_every_line_is_an_exact_pin(filename):
    for name, req in pins(filename).items():
        only_version(req)
        assert req.url is None and not req.extras, f"{name} should be a plain name==version"


@pytest.mark.parametrize("spec", PYPROJECT["project"]["dependencies"])
def test_each_direct_dependency_is_pinned_inside_its_allowed_range(spec):
    wanted = Requirement(spec)
    pin = RUNTIME[canonicalize_name(wanted.name)]
    assert wanted.specifier.contains(only_version(pin)), f"{pin} is outside {wanted}"


@pytest.mark.parametrize("spec", PYPROJECT["project"]["optional-dependencies"]["dev"])
def test_each_test_tool_is_pinned_inside_its_allowed_range(spec):
    wanted = Requirement(spec)
    pin = DEV[canonicalize_name(wanted.name)]
    assert wanted.specifier.contains(only_version(pin)), f"{pin} is outside {wanted}"


def test_the_dev_file_builds_on_the_runtime_file_and_installs_the_project():
    lines = [ln.strip() for ln in (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()]
    assert "-r requirements.txt" in lines
    assert lines[-1] == "-e ."
    assert not set(DEV) & set(RUNTIME), "a package is pinned in both files"


def test_every_direct_dependency_has_a_range_with_an_upper_bound():
    # An open-ended range would let the next major version in; it has not been tested.
    for spec in [*PYPROJECT["project"]["dependencies"], *PYPROJECT["project"]["optional-dependencies"]["dev"]]:
        operators = {s.operator for s in Requirement(spec).specifier}
        assert operators & {"<", "<=", "~=", "=="}, f"{spec} has no upper bound"


def test_the_runtime_pins_cover_what_the_app_imports():
    # A direct import missing from the pins would be installed unpinned as someone else's dependency.
    for name in ("pandas", "pyarrow", "streamlit", "groq", "pydantic", "python-dotenv", "huggingface-hub", "ftfy"):
        assert name in RUNTIME, f"{name} is not pinned"
