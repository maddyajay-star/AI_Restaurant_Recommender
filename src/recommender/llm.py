"""The Groq call: output schema, request, and mapping of every failure to a reason.

Architecture.md section 5.4. This module only talks to the API and parses the answer.
Checking the picks against the candidates is `validation.py`; deciding what to do on a
failure (retry once, fall back) is `service.py`.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import groq
from pydantic import BaseModel, ConfigDict, ValidationError

from .config import Settings, redact
from .models import FallbackReason

logger = logging.getLogger("recommender.llm")

SCHEMA_NAME = "recommendation_result"
TRANSPORT_BACKOFF_SECONDS = 0.5
# Added to LLM_TIMEOUT_SECONDS for the hard deadline on a whole call. The SDK's own timeout
# error, which says more, wins whenever it fires first.
DEADLINE_GRACE_SECONDS = 2.0


# --- Output schema (section 5.4) -----------------------------------------------------
# Groq's strict mode needs every field required and no extra fields, so: no defaults,
# and extra="forbid" (which becomes additionalProperties: false).
# The schema has no "caveats" field: the caveats on a card come from the data (P2-30,
# P3-18), never from the model.


class RankedPick(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: str  # must be one of the candidate IDs
    rank: int  # 1 = best fit
    explanation: str  # why it fits, 2-3 sentences
    matched_preferences: list[str]  # e.g. ["medium budget", "Italian", "family-friendly (inferred)"]


class RecommendationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    picks: list[RankedPick]


def strict_json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The model's JSON schema with $refs inlined and titles removed.

    Smaller, and avoids relying on $defs support in strict mode.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].rsplit("/", 1)[-1]])
            return {k: walk(v) for k, v in node.items() if k not in ("title", "default")}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


# --- Result and failures --------------------------------------------------------------


@dataclass(frozen=True)
class LLMReply:
    result: RecommendationResult
    model: str  # the model that served the call (response.model)
    prompt_tokens: int
    completion_tokens: int  # includes reasoning tokens
    reasoning_tokens: int
    latency_seconds: float


class LLMFailure(Exception):
    """One LLM call failed. `reason` says why; `message` is fit for the log, not for users."""

    # Content failures are worth one more try; transport and account failures are not.
    CONTENT_REASONS = frozenset({"truncated", "empty", "invalid_output"})

    def __init__(self, reason: FallbackReason, message: str, *, prompt_tokens: int = 0, completion_tokens: int = 0,
                 reasoning_tokens: int = 0, latency_seconds: float = 0.0, model: str | None = None):
        message = redact(message)  # a key must never reach a log line, even if a server echoed it (P6-04)
        super().__init__(f"{reason}: {message}")
        self.reason = reason
        self.message = message
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.reasoning_tokens = reasoning_tokens
        self.latency_seconds = latency_seconds
        self.model = model

    @property
    def worth_retrying(self) -> bool:
        return self.reason in self.CONTENT_REASONS


class Ranker(Protocol):
    """Anything that can answer one ranking request. `GroqRanker` is the real one."""

    def rank(self, system: str, user: str, *, transport_retries: int | None = None) -> LLMReply: ...


# --- The Groq client ------------------------------------------------------------------


class GroqRanker:
    """Sends the prompt to Groq and returns the parsed answer, or raises LLMFailure."""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings
        self._client = client
        self._sleep = sleep

    def _get_client(self) -> Any:
        if self._client is None:
            if not self.settings.groq_api_key:
                raise LLMFailure("not_configured", "GROQ_API_KEY is not set")
            # The SDK's own retries are off: it would wait out `retry-after` on a 429,
            # but the UI should fall back straight away. Transport retries happen in `rank`.
            self._client = groq.Groq(
                api_key=self.settings.groq_api_key,
                timeout=self.settings.llm_timeout_seconds,
                max_retries=0,
            )
        return self._client

    def rank(self, system: str, user: str, *, transport_retries: int | None = None) -> LLMReply:
        """One ranking request. Timeouts, dropped connections and 5xx errors are retried up to
        `transport_retries` times (default: LLM_MAX_RETRIES). A 429, a bad request or an
        authentication error is never retried."""
        retries = self.settings.llm_max_retries if transport_retries is None else transport_retries
        client = self._get_client()
        attempt = 0
        while True:
            started = time.perf_counter()
            try:
                response = self._create_within_deadline(client, system, user)
            except Exception as exc:  # mapped below; anything unmapped becomes "unexpected"
                failure = classify_exception(exc, time.perf_counter() - started)
                if failure.reason in ("timeout", "connection", "server_error") and attempt < retries:
                    attempt += 1
                    logger.warning("groq call failed (%s); retry %d of %d", failure.reason, attempt, retries)
                    self._sleep(TRANSPORT_BACKOFF_SECONDS * attempt)
                    continue
                raise failure from exc
            return parse_response(response, time.perf_counter() - started)


    def _create(self, client: Any, system: str, user: str) -> Any:
        return client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": SCHEMA_NAME,
                    "strict": True,
                    "schema": strict_json_schema(RecommendationResult),
                },
            },
            reasoning_effort=self.settings.llm_effort,
            include_reasoning=False,
            max_completion_tokens=self.settings.llm_max_completion_tokens,
        )

    def _create_within_deadline(self, client: Any, system: str, user: str) -> Any:
        """One API call that cannot take longer than the timeout plus a short grace period.

        The SDK's timeout applies to each socket operation, not to the whole call. A server
        that keeps sending bytes, or a stalled lookup, never trips it: a live run once sat in
        one call for about 12 minutes. So the call runs in a worker thread that is abandoned at
        the deadline (it ends on its own later) and the failure counts as a timeout.
        """
        outcome: dict[str, Any] = {}

        def work() -> None:
            try:
                outcome["response"] = self._create(client, system, user)
            except BaseException as exc:  # handed to the caller's thread below
                outcome["error"] = exc

        limit = self.settings.llm_timeout_seconds + DEADLINE_GRACE_SECONDS
        worker = threading.Thread(target=work, name="groq-call", daemon=True)
        worker.start()
        worker.join(limit)
        if worker.is_alive():
            raise LLMFailure("timeout", f"no complete answer within {limit:.0f} s (overall deadline)", latency_seconds=limit)
        if "error" in outcome:
            raise outcome["error"]
        return outcome["response"]


def classify_exception(exc: Exception, latency: float) -> LLMFailure:
    """Map a Groq SDK exception to a failure reason (edge cases P0-03, P3-23 to P3-26)."""
    if isinstance(exc, LLMFailure):
        return exc
    message = getattr(exc, "message", None) or str(exc)
    kwargs = {"latency_seconds": latency}
    # The SDK wraps the httpx error that caused the failure. Its class name (ConnectError,
    # ReadTimeout, RemoteProtocolError...) says what went wrong and holds no request data.
    cause = f" ({type(exc.__cause__).__name__})" if exc.__cause__ is not None else ""
    if isinstance(exc, groq.APITimeoutError):  # before APIConnectionError, its parent
        return LLMFailure("timeout", f"request timed out{cause}", **kwargs)
    if isinstance(exc, groq.APIConnectionError):
        return LLMFailure("connection", f"could not reach api.groq.com{cause}", **kwargs)
    if isinstance(exc, groq.RateLimitError):
        return LLMFailure("rate_limit", message, **kwargs)
    if isinstance(exc, (groq.AuthenticationError, groq.PermissionDeniedError)):
        return LLMFailure("auth", message, **kwargs)
    if isinstance(exc, groq.APIStatusError):
        status = exc.status_code
        if status == 413:
            # Groq also answers 413 when a request would take the minute's tokens over the limit, even for a
            # prompt far below it (seen on gpt-oss-20b: "(TPM): Limit 8000, Requested 8881" for a 3,700-token
            # prompt). That is a rate limit that passes, not a request that must be made smaller.
            if "(TPM)" in message:
                return LLMFailure("rate_limit", message, **kwargs)
            return LLMFailure("request_too_large", message, **kwargs)
        if status >= 500:
            return LLMFailure("server_error", f"HTTP {status}: {message}", **kwargs)
        if status in (400, 404, 422):
            return LLMFailure("bad_request", f"HTTP {status}: {message}", **kwargs)
        return LLMFailure("api_error", f"HTTP {status}: {message}", **kwargs)
    if isinstance(exc, groq.APIError):
        return LLMFailure("api_error", message, **kwargs)
    return LLMFailure("unexpected", f"{type(exc).__name__}: {exc}", **kwargs)


def parse_response(response: Any, latency: float) -> LLMReply:
    """Turn a chat completion into an LLMReply, or raise LLMFailure (P3-10, P3-21, P3-22)."""
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning_tokens = int(getattr(details, "reasoning_tokens", 0) or 0)
    served_by = getattr(response, "model", None)
    counts = dict(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        reasoning_tokens=reasoning_tokens,
        latency_seconds=latency,
        model=served_by,
    )

    choices = getattr(response, "choices", None) or []
    if not choices:
        raise LLMFailure("empty", "the response has no choices", **counts)
    choice = choices[0]
    finish = getattr(choice, "finish_reason", None)
    if finish == "length":
        raise LLMFailure("truncated", "the answer hit the completion-token limit", **counts)
    if finish != "stop":
        raise LLMFailure("empty", f"unexpected finish_reason {finish!r}", **counts)
    content = (getattr(choice.message, "content", None) or "").strip()
    if not content:
        raise LLMFailure("empty", "the answer has no content", **counts)
    try:
        result = RecommendationResult.model_validate_json(content)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "answer"
        raise LLMFailure("invalid_output", f"{where}: {first['msg']}", **counts) from exc
    return LLMReply(result=result, model=served_by or "unknown", **{k: v for k, v in counts.items() if k != "model"})
