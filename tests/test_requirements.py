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
STREAMLIT = pins("requirements-streamlit.txt")
DEV = pins("requirements-dev.txt")
EXTRAS = PYPROJECT["project"]["optional-dependencies"]
ALL = {**RUNTIME, **STREAMLIT, **DEV}  # a package is pinned in exactly one of the three files


@pytest.mark.parametrize("filename", ["requirements.txt", "requirements-streamlit.txt", "requirements-dev.txt"])
def test_every_line_is_an_exact_pin(filename):
    for name, req in pins(filename).items():
        only_version(req)
        assert req.url is None and not req.extras, f"{name} should be a plain name==version"


@pytest.mark.parametrize("spec", PYPROJECT["project"]["dependencies"])
def test_each_direct_dependency_is_pinned_inside_its_allowed_range(spec):
    wanted = Requirement(spec)
    pin = RUNTIME[canonicalize_name(wanted.name)]
    assert wanted.specifier.contains(only_version(pin)), f"{pin} is outside {wanted}"


@pytest.mark.parametrize(
    ("extra", "pinned"),
    [("ui", STREAMLIT), ("build", DEV), ("dev", DEV)],
)
def test_each_optional_dependency_is_pinned_inside_its_allowed_range(extra, pinned):
    for spec in EXTRAS[extra]:
        wanted = Requirement(spec)
        pin = pinned[canonicalize_name(wanted.name)]
        assert wanted.specifier.contains(only_version(pin)), f"{pin} is outside {wanted}"


def test_the_files_build_on_each_other_and_install_the_project():
    streamlit = [ln.strip() for ln in (ROOT / "requirements-streamlit.txt").read_text(encoding="utf-8").splitlines()]
    assert "-r requirements.txt" in streamlit
    dev = [ln.strip() for ln in (ROOT / "requirements-dev.txt").read_text(encoding="utf-8").splitlines()]
    assert "-r requirements.txt" in dev and "-r requirements-streamlit.txt" in dev
    assert dev[-1] == "-e ."
    assert not set(DEV) & set(RUNTIME) and not set(STREAMLIT) & set(RUNTIME) and not set(DEV) & set(STREAMLIT), (
        "a package is pinned in more than one file"
    )


def test_every_direct_dependency_has_a_range_with_an_upper_bound():
    # An open-ended range would let the next major version in; it has not been tested.
    specs = [*PYPROJECT["project"]["dependencies"], *(s for group in EXTRAS.values() for s in group)]
    for spec in specs:
        operators = {s.operator for s in Requirement(spec).specifier}
        assert operators & {"<", "<=", "~=", "=="}, f"{spec} has no upper bound"


def test_the_runtime_pins_cover_what_the_api_imports():
    # A direct import missing from the pins would be installed unpinned as someone else's dependency.
    for name in ("pandas", "pyarrow", "groq", "pydantic", "python-dotenv", "ftfy", "fastapi", "httpx"):
        assert name in RUNTIME, f"{name} is not pinned"


def test_the_function_bundle_leaves_out_the_heavy_interface_packages():
    # Vercel installs requirements.txt only. Streamlit and its dependencies would not fit in the function.
    for name in ("streamlit", "altair", "pydeck", "huggingface-hub", "pytest"):
        assert name not in RUNTIME, f"{name} must not be in requirements.txt"
