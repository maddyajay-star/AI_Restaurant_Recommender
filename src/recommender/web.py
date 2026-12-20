"""The web API: JSON routes over `recommend()`, for Vercel (docs/deployment-plan.md, phase V2).

    GET  /api/health      is it up, with which data, is AI set up
    GET  /api/options     the choices the form offers
    POST /api/recommend   a `Preferences` body in, what the page shows out (see webview.py)

The page is static files; this is the only server code. Every failure is a short plain message: no
stack trace, setting or key ever leaves the server.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from .config import (
    ConfigError,
    RedactingFilter,
    Settings,
    check_credentials,
    load_settings,
    prepare_environment,
)
from .data import DataUnavailableError, Dataset, load_dataset
from .limits import Limiter, make_limiter, visitor_id
from .cache import ResultCache
from .llm import Ranker
from .models import Preferences
from .service import recommend
from .webview import AI_OFF_NOTICE, LIMIT_NOTICE, options_view, response_view

logger = logging.getLogger("recommender.web")
MAX_BODY_BYTES = 16_000  # a search is a few hundred bytes; free text is capped at 500 characters

Services = tuple[Settings, Dataset]


def load_services() -> Services:
    """Settings and the dataset, as the Streamlit app loads them."""
    prepare_environment()
    settings = load_settings()
    check_credentials(settings)  # only stops when REQUIRE_GROQ_API_KEY=true
    dataset = load_dataset()
    dataset.check_budget_limits(settings.budget_low_max, settings.budget_medium_max)
    return settings, dataset


def _setup_logging() -> None:
    root = logging.getLogger("recommender")
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        handler.addFilter(RedactingFilter())  # a key-shaped string never reaches the log
        root.addHandler(handler)
        root.setLevel(logging.INFO)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status, headers={"Cache-Control": "no-store"})


def create_app(
    services: Callable[[], Services] = load_services,
    *,
    ranker: Ranker | None = None,
    limiter: Limiter | None = None,
    cache: ResultCache | None = None,
) -> FastAPI:
    """The app. `services`, `ranker`, `limiter` and `cache` can be replaced, which is how the tests run it.
    By default the cache is the shared in-memory one of this instance."""
    _setup_logging()
    app = FastAPI(title="Restaurant Recommender", docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()
    loaded: dict[str, Any] = {}

    def get_services() -> Services:
        """Loaded on the first request and kept for this instance. A failure is not kept, so a fixed
        deployment recovers without a restart."""
        with lock:
            if "services" not in loaded:
                loaded["services"] = services()
            return loaded["services"]

    def get_limiter(settings: Settings) -> Limiter:
        with lock:
            if "limiter" not in loaded:
                loaded["limiter"] = limiter or make_limiter(settings.web_ai_per_hour)
            return loaded["limiter"]

    def unavailable(exc: Exception) -> JSONResponse:
        logger.error("the service is not ready: %s", type(exc).__name__)
        return _error(503, "The service is not ready. Please try again later.")

    @app.get("/api/health")
    def health() -> Any:
        try:
            settings, dataset = get_services()
        except (DataUnavailableError, ConfigError) as exc:
            return unavailable(exc)
        return JSONResponse(
            {
                "status": "ok",
                "dataset_version": dataset.version,
                "ai_configured": bool(settings.groq_api_key),
                "ai_enabled": settings.web_ai_enabled,
            },
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/options")
    def options() -> Any:
        try:
            settings, dataset = get_services()
        except (DataUnavailableError, ConfigError) as exc:
            return unavailable(exc)
        return JSONResponse(options_view(dataset, settings), headers={"Cache-Control": "public, max-age=300"})

    @app.post("/api/recommend")
    async def search(request: Request) -> Any:
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > MAX_BODY_BYTES:
            return _error(413, "The request is too large.")
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return _error(413, "The request is too large.")
        try:
            prefs = Preferences.model_validate_json(body)
        except ValidationError as exc:  # the messages name the allowed values and never repeat the input
            problems = [f"{'.'.join(str(p) for p in e['loc']) or 'request'}: {e['msg']}" for e in exc.errors()]
            return JSONResponse({"error": "Please check your choices.", "problems": problems}, status_code=422)
        return await _run(request, prefs)

    async def _run(request: Request, prefs: Preferences) -> Any:
        from starlette.concurrency import run_in_threadpool  # the search blocks (data work, one LLM call)

        return await run_in_threadpool(_search_sync, dict(request.headers), request.client.host if request.client else "", prefs)

    def _search_sync(headers: dict[str, str], client_host: str, prefs: Preferences) -> Any:
        try:
            settings, dataset = get_services()
        except (DataUnavailableError, ConfigError) as exc:
            return unavailable(exc)
        notice = None
        use_ai = True  # with no key and no ranker, recommend() itself answers from the data and says why
        if not settings.web_ai_enabled:
            use_ai, notice = False, AI_OFF_NOTICE
        elif (settings.groq_api_key or ranker is not None) and not get_limiter(settings).allow(visitor_id(headers, client_host)):
            use_ai, notice = False, LIMIT_NOTICE
        try:
            response = recommend(prefs, dataset=dataset, settings=settings, ranker=ranker, cache=cache, use_ai=use_ai)
        except (DataUnavailableError, ConfigError) as exc:
            return unavailable(exc)
        except Exception:  # never show a stack trace or a setting
            logger.exception("recommend() failed")
            return _error(500, "Something went wrong while finding restaurants. Please try again.")
        return JSONResponse(response_view(response, prefs, settings, notice=notice), headers={"Cache-Control": "no-store"})

    return app
