"""Release check: make sure no secret or raw data is about to be committed (Phase 6, P6-07).

It looks at the files Git would commit: everything tracked, plus untracked files that are not
ignored (what `git add .` would pick up). With `staged_only=True` (the pre-commit hook) it looks
only at what is staged, reading the staged content.

Rules, each reported as an error unless marked as a warning:
- Files that must never be committed: `.env` and `.env.*` (not the `.example`/`.sample`
  templates), `.streamlit/secrets.toml`, private key files, anything in `data/raw/`.
- Files over `MAX_FILE_BYTES` (the raw CSV is 574 MB; a deployment copy of the processed data is about 1 MB).
- Text that looks like a credential: a Groq, Hugging Face, GitHub, OpenAI/Anthropic-style or AWS key, a
  private-key block, or `GROQ_API_KEY=<value>` with a real-looking value.
- The exact `GROQ_API_KEY` in the local `.env`, found anywhere else.
- `.env`, `.streamlit/secrets.toml` and `data/raw/zomato.csv` must be matched by .gitignore.
- History: a commit that ever contained one of those files or a key-like string (the key must then be
  revoked, because deleting it from the latest commit does not remove it from history).
- Warning only: processed data is tracked (fine for a deployment branch; mind the dataset's licence).

Nothing here ever prints a secret: findings give the file, the line number and the rule.
A line containing `release-check: allow` is skipped (for a deliberate dummy value).
"""

from __future__ import annotations

import fnmatch
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_SCAN_BYTES = 2 * 1024 * 1024  # larger text files are reported by size; they are not read
ALLOW_MARKER = "release-check: allow"

# Paths (relative to the project root, forward slashes) that must never be committed.
FORBIDDEN_PATTERNS = (
    ".env",
    ".env.*",
    "**/.env",
    "**/.env.*",
    ".streamlit/secrets.toml",
    "**/secrets.toml",
    "data/raw/*",
    "**/*.pem",
    "**/*.p12",
    "**/id_rsa",
    "**/id_ed25519",
)
# Templates and placeholders that are meant to be committed.
ALLOWED_PATHS = (".env.example", ".env.sample", ".env.template", "data/raw/.gitkeep")
MUST_BE_IGNORED = (".env", ".streamlit/secrets.toml", "data/raw/zomato.csv")

KEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Groq API key", re.compile(r"\bgsk_[A-Za-z0-9]{40,}\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}\b")),
    ("OpenAI or Anthropic style key", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{32,}")),
    ("AWS access key id", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private key block", re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----")),
)
HISTORY_REGEX = (
    "gsk_[A-Za-z0-9]{40,}|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}"
    "|sk-[A-Za-z0-9_-]{32,}|AKIA[0-9A-Z]{16}|-----BEGIN ([A-Z]+ )?PRIVATE KEY-----"
)
_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?GROQ_API_KEY\s*[=:]\s*[\"']?([^\s\"'#]+)")
_PLACEHOLDER = re.compile(r"^(?:<.*>|\.{3}|x+|your[-_ ]?.*|changeme|example.*|\$\{?.*|%.*|.*_here|none|null|true|false)$", re.IGNORECASE)


@dataclass(frozen=True)
class Finding:
    severity: str  # "error" or "warning"
    rule: str
    path: str
    detail: str = ""

    def __str__(self) -> str:
        where = f"{self.path}: " if self.path else ""
        return f"[{self.severity.upper()}] {where}{self.rule}" + (f" ({self.detail})" if self.detail else "")


class GitUnavailableError(RuntimeError):
    """Git is not installed, or the folder is not a Git repository."""


def _git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    if shutil.which("git") is None:
        raise GitUnavailableError("git is not installed or not on PATH")
    done = subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=False)
    if check and done.returncode != 0:
        raise GitUnavailableError(done.stderr.decode("utf-8", "replace").strip() or "git failed")
    return done


def _split_nul(raw: bytes) -> list[str]:
    return [p.decode("utf-8", "surrogateescape") for p in raw.split(b"\0") if p]


def candidate_files(root: Path, staged_only: bool) -> list[str]:
    """Paths Git would commit, relative to the root."""
    _git(root, "rev-parse", "--is-inside-work-tree")
    if staged_only:
        out = _git(root, "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").stdout
        return sorted(_split_nul(out))
    out = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z").stdout
    return sorted(set(_split_nul(out)))


def _is_forbidden(path: str) -> bool:
    if path in ALLOWED_PATHS or path.endswith(("/.env.example", "/.env.sample", "/.env.template")):
        return False
    return any(fnmatch.fnmatchcase(path, pattern) for pattern in FORBIDDEN_PATTERNS)


def _read(root: Path, path: str, staged_only: bool) -> bytes | None:
    """The content that would be committed, or None if it cannot be read."""
    if staged_only:
        done = _git(root, "show", f":{path}", check=False)
        return done.stdout if done.returncode == 0 else None
    try:
        return (root / path).read_bytes()
    except OSError:
        return None


def _size(root: Path, path: str, staged_only: bool) -> int | None:
    if staged_only:
        done = _git(root, "cat-file", "-s", f":{path}", check=False)
        return int(done.stdout.strip()) if done.returncode == 0 and done.stdout.strip() else None
    try:
        return (root / path).stat().st_size
    except OSError:
        return None


def scan_text(text: str, path: str, exact_secret: str | None = None) -> list[Finding]:
    """Credential-looking text in one file. Never includes the matched text in a finding."""
    findings: list[Finding] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if ALLOW_MARKER in line:
            continue
        for label, pattern in KEY_PATTERNS:
            if pattern.search(line):
                findings.append(Finding("error", f"looks like a {label}", path, f"line {number}"))
        match = _ASSIGNMENT.match(line)
        if match and not _PLACEHOLDER.match(match.group(1)) and len(match.group(1)) >= 8:
            findings.append(Finding("error", "GROQ_API_KEY is set to a value", path, f"line {number}"))
        if exact_secret and exact_secret in line:
            findings.append(Finding("error", "contains the GROQ_API_KEY from your .env", path, f"line {number}"))
    return findings


def local_secret(root: Path) -> str | None:
    """The GROQ_API_KEY value in the local .env (not the process environment), or None."""
    try:
        text = (root / ".env").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in text.splitlines():
        match = _ASSIGNMENT.match(line)
        if match and len(match.group(1)) >= 8 and not _PLACEHOLDER.match(match.group(1)):
            return match.group(1)
    return None


def _check_ignored(root: Path) -> list[Finding]:
    findings = []
    for path in MUST_BE_IGNORED:
        if _git(root, "check-ignore", "-q", "--no-index", path, check=False).returncode != 0:
            findings.append(Finding("error", "is not matched by .gitignore", path, "add it to .gitignore"))
    return findings


def _check_history(root: Path) -> list[Finding]:
    """Commits that ever held a forbidden file or a key. Needs at least one commit."""
    if _git(root, "rev-parse", "--verify", "-q", "HEAD", check=False).returncode != 0:
        return []  # no commits yet
    findings = []
    names = _git(root, "log", "--all", "--name-only", "--pretty=format:", "--diff-filter=A", check=False).stdout
    seen = {p for p in names.decode("utf-8", "replace").splitlines() if p and _is_forbidden(p)}
    for path in sorted(seen):
        findings.append(Finding("error", "was committed in the past (history)", path, "revoke any key that was in it"))
    # `git log -G` takes a POSIX extended regex (no \b or (?:...)), so the key shapes are repeated here.
    hits = _git(root, "log", "--all", "-G", HISTORY_REGEX, "--pretty=format:%h", check=False).stdout.decode().split()
    for commit in hits:
        findings.append(Finding("error", "a past commit contains a key-like string", f"commit {commit}", "revoke that key"))
    return findings


def check(root: Path, *, staged_only: bool = False, history: bool = True) -> list[Finding]:
    """Run every rule. Raises GitUnavailableError when `root` is not a Git work tree."""
    findings: list[Finding] = []
    secret = local_secret(root)
    for path in candidate_files(root, staged_only):
        if _is_forbidden(path):
            findings.append(Finding("error", "must never be committed", path))
            continue
        if path.startswith("data/processed/") and not path.endswith(".gitkeep"):
            findings.append(
                Finding("warning", "processed data is tracked", path, "fine for a deployment branch; check the dataset's licence")
            )
        size = _size(root, path, staged_only)  # before reading: the raw CSV is 574 MB
        if size is not None and size > MAX_FILE_BYTES:
            findings.append(Finding("error", "file is too large to commit", path, f"{size / 1024 / 1024:.1f} MB; limit {MAX_FILE_BYTES // 1024 // 1024} MB"))
            continue
        content = _read(root, path, staged_only)
        if content is None or b"\0" in content[:8192] or len(content) > MAX_SCAN_BYTES:
            continue  # binary or oversized: not scanned for text
        findings += scan_text(content.decode("utf-8", errors="replace"), path, secret)
    findings += _check_ignored(root)
    if history and not staged_only:
        findings += _check_history(root)
    return findings


def errors(findings: list[Finding]) -> list[Finding]:
    return [f for f in findings if f.severity == "error"]
