"""Smoke test: confirm the settings load, the Groq key works, and the model can
return strict structured output (which the recommender depends on).

Run from the project root:
    python scripts/smoke_test_llm.py

Exit code 0 means credentials and network access work. Costs a fraction of a cent.
"""

from __future__ import annotations

import json
import sys

import groq

from recommender.config import ConfigError, credential_source, load_settings, prepare_environment

SCHEMA = {
    "type": "object",
    "properties": {"reply": {"type": "string"}, "number": {"type": "integer"}},
    "required": ["reply", "number"],
    "additionalProperties": False,
}


def main() -> int:
    prepare_environment()
    try:
        settings = load_settings()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2

    print(f"Model:       {settings.llm_model} (reasoning effort: {settings.llm_effort})")
    print(f"Credentials: {credential_source(settings)}")
    if not settings.groq_api_key:
        print("FAILED: GROQ_API_KEY is not set. Add it to .env (see .env.example).", file=sys.stderr)
        return 1

    try:
        client = groq.Groq(
            api_key=settings.groq_api_key,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": 'Reply with the word "ok" and the number 7.'}],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "smoke_test", "strict": True, "schema": SCHEMA},
            },
            reasoning_effort="low",
            include_reasoning=False,
            max_completion_tokens=2000,
        )
    except groq.AuthenticationError:
        print("FAILED: authentication error. Check GROQ_API_KEY.", file=sys.stderr)
        return 1
    except groq.PermissionDeniedError as exc:
        print(f"FAILED: permission denied (key revoked, or the model is blocked for this account): {exc.message}", file=sys.stderr)
        return 1
    except groq.NotFoundError as exc:
        print(f"FAILED: model {settings.llm_model!r} not found: {exc.message}", file=sys.stderr)
        return 1
    except groq.BadRequestError as exc:
        print(f"FAILED: the request was rejected (check LLM_MODEL and the SDK version): {exc.message}", file=sys.stderr)
        return 1
    except groq.RateLimitError:
        print("FAILED: rate limited. Try again in a minute.", file=sys.stderr)
        return 1
    except groq.APIStatusError as exc:
        print(f"FAILED: Groq returned HTTP {exc.status_code}: {exc.message}", file=sys.stderr)
        return 1
    except groq.APITimeoutError:
        print(f"FAILED: request timed out after {settings.llm_timeout_seconds} s.", file=sys.stderr)
        return 1
    except groq.APIConnectionError:
        print("FAILED: could not reach api.groq.com. Check your network, firewall or HTTPS_PROXY.", file=sys.stderr)
        return 1

    choice = response.choices[0]
    if choice.finish_reason != "stop":
        print(f"FAILED: the answer was cut off (finish_reason={choice.finish_reason}).", file=sys.stderr)
        return 1
    try:
        parsed = json.loads(choice.message.content or "")
    except json.JSONDecodeError:
        print(f"FAILED: the answer was not valid JSON: {choice.message.content!r}", file=sys.stderr)
        return 1

    usage = response.usage
    print(f"Reply:       {parsed}")
    print(f"Served by:   {response.model}")
    print(f"Tokens:      {usage.prompt_tokens} in / {usage.completion_tokens} out")
    print("PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
