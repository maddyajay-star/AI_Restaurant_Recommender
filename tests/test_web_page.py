"""The static page and the Vercel configuration (docs/deployment-plan.md, V3 and V4).

There is no JavaScript engine in the test environment, so these are checks on the files: no way for text from the
server to become HTML, every element the script looks for exists, and the deployment settings fit together.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PAGE = (ROOT / "public" / "index.html").read_text(encoding="utf-8")
SCRIPT = (ROOT / "public" / "app.js").read_text(encoding="utf-8")
CONFIG = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))


# --- The page never turns text from the server into HTML ----------------------------------------------


@pytest.mark.parametrize(
    "forbidden",
    [r"\.innerHTML", r"\.outerHTML", r"insertAdjacentHTML", r"document\.write", r"\beval\s*\(", r"new\s+Function", r"setTimeout\s*\(\s*[\"']", r"createContextualFragment", r"DOMParser"],
)
def test_the_script_has_no_way_to_build_html_from_text(forbidden):
    assert not re.search(forbidden, SCRIPT), f"app.js uses {forbidden}"


def test_the_script_starts_in_strict_mode_and_only_calls_its_own_api():
    assert SCRIPT.lstrip().startswith('"use strict";')
    urls = set(re.findall(r'fetch\(\s*"([^"]+)"', SCRIPT))
    assert urls == {"/api/options", "/api/recommend"}


def test_every_element_the_script_looks_up_is_in_the_page():
    ids_in_page = set(re.findall(r'\bid="([^"]+)"', PAGE))
    wanted = set(re.findall(r'\$\("([^"]+)"\)', SCRIPT))
    assert wanted <= ids_in_page, f"missing in index.html: {sorted(wanted - ids_in_page)}"


def test_the_page_has_no_inline_script_style_or_event_handler():
    # The content security policy allows only files from this site, so any of these would also be blocked.
    assert not re.search(r"<script(?![^>]*\bsrc=)", PAGE)
    assert "<style" not in PAGE and not re.search(r"\sstyle=", PAGE)
    assert not re.search(r"\son[a-z]+\s*=", PAGE)


def test_the_page_loads_only_its_own_files_and_the_two_font_hosts():
    hosts = set(re.findall(r'(?:src|href)="https?://([^/"]+)', PAGE))
    assert hosts <= {"fonts.googleapis.com", "fonts.gstatic.com"}


def test_the_page_is_usable_without_a_mouse_and_on_a_phone():
    assert '<html lang="en">' in PAGE and 'name="viewport"' in PAGE
    assert PAGE.count("<label") + PAGE.count("<legend") >= 6  # every control is named
    assert 'aria-live="polite"' in PAGE
    assert "prefers-reduced-motion" in (ROOT / "public" / "styles.css").read_text(encoding="utf-8")


def test_the_page_follows_the_ui_rules_no_badges_shadows_or_sparkles():
    css = (ROOT / "public" / "styles.css").read_text(encoding="utf-8")
    assert "box-shadow" not in css and "badge" not in (css + PAGE + SCRIPT).lower()


# --- Vercel -------------------------------------------------------------------------------------------


def test_the_entrypoint_exists_and_exposes_an_app():
    sys.path.insert(0, str(ROOT))
    try:
        module = importlib.import_module("api.index")
    finally:
        sys.path.remove(str(ROOT))
    from fastapi import FastAPI

    assert isinstance(module.app, FastAPI)


def test_the_function_is_configured_and_the_data_and_code_are_bundled():
    function = CONFIG["functions"]["api/index.py"]
    assert 30 <= function["maxDuration"] <= 300
    assert "src/**" in function["includeFiles"] and "data/processed/**" in function["includeFiles"]
    assert CONFIG["rewrites"] == [{"source": "/api/(.*)", "destination": "/api/index"}]
    assert CONFIG["outputDirectory"] == "public"


def test_the_ignore_file_keeps_what_the_function_needs():
    lines = [ln.strip() for ln in (ROOT / ".vercelignore").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    for needed in ("src", "api", "public", "data/processed", "requirements.txt", "vercel.json"):
        assert not any(ln.strip("/*") == needed or ln.startswith(needed + "/") for ln in lines), f".vercelignore drops {needed}"
    for secret in (".env", ".venv/", "data/raw/"):
        assert secret in lines


def test_the_security_headers_are_set_and_scripts_must_come_from_this_site():
    headers = {h["key"]: h["value"] for rule in CONFIG["headers"] for h in rule["headers"]}
    policy = headers["Content-Security-Policy"]
    assert "default-src 'self'" in policy and "frame-ancestors 'none'" in policy and "connect-src 'self'" in policy
    assert "unsafe-inline" not in policy and "unsafe-eval" not in policy and "script-src" not in policy.replace("default-src", "")
    assert headers["X-Content-Type-Options"] == "nosniff"


def test_python_is_pinned_to_a_version_the_project_supports():
    assert (ROOT / ".python-version").read_text(encoding="utf-8").strip() == "3.12"


def test_no_secret_or_local_state_is_part_of_the_deployment_files():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".vercel/" in gitignore and ".env" in gitignore
