# Deployment plan: Vercel

Status (2026-12-20): **the code for V1 to V5 is written and tested; nothing is deployed.** What is left is yours: decide D2 and commit the data, set the environment variables, import the repository into Vercel, check the result (V6). Marks in section 4 show which items are done. Sizes and times marked *(measure)* are still estimates until the first Vercel build, except the function size, measured locally in V1.

## 1. Why this needs a rebuild of the interface

Importing the repository into Vercel failed with "No python entrypoint found". Adding an entrypoint setting would not fix it: Vercel runs Python only as short-lived serverless functions behind a web framework (FastAPI, Flask, Django), while `app/streamlit_app.py` needs a long-running server and one WebSocket per visitor. Streamlit cannot run there.

What does carry over untouched is everything behind the interface. `recommend(prefs, dataset=, settings=, ranker=, cache=, use_ai=)` in `src/recommender/service.py` takes a `Preferences` and returns a `RecommendationResponse`, both Pydantic models, and has no Streamlit code in it. The plan is therefore:

```
browser  --->  static page (public/)  --->  POST /api/recommend  --->  FastAPI function  --->  recommend()
                                                                                          --->  Groq (LLM)
                                                                                          --->  data/processed/restaurants.parquet (bundled, read-only)
```

If you would rather not rebuild, host the Streamlit app unchanged on Streamlit Community Cloud, Hugging Face Spaces, Render or Railway (README, "Deploying"). That is a few hours of work, against roughly four days for this plan. The rest of this document assumes Vercel is required.

## 2. Decisions to confirm before starting

| # | Question | Recommendation |
|---|---|---|
| D1 | Is the deployed site public, or behind a password or Vercel login? | Behind Vercel Deployment Protection until V5 (abuse limits) is done. Section 6 explains why. |
| D2 | May the processed dataset be published? The Hugging Face dataset card declares no licence, and the data derives from Zomato listings. | Check first. The function needs the 1 MB parquet file in the repository (V1). If you cannot confirm, keep the repository private. |
| D3 | Frontend: plain HTML, CSS and JavaScript, or a framework (Next.js, React)? | Plain static files. The interface is one form and a list of cards; a framework adds a build step and a second runtime for no gain. |
| D4 | Keep the Streamlit app in the repository? | Yes, as the local and reference interface. Both interfaces call the same `recommend()`. |
| D5 | A shared rate limiter (needs Upstash Redis or Vercel KV), or accept Groq's own limit as the only brake? | Start without; add if D1 goes public (V5). |

## 3. Target layout

```
api/
  index.py            FastAPI app; Vercel finds it as the entrypoint (api/index.py is on its list)
public/
  index.html          the form and the results area
  app.js              calls /api/*, builds cards with textContent only
  styles.css          adapted from app/styles.css and the Stitch design
src/recommender/      unchanged
data/processed/       restaurants.parquet + data_report.json (committed on purpose, see V1)
vercel.json           function settings and routing
requirements.txt      slim runtime list for Vercel (see 5.1)
requirements-streamlit.txt   the extra packages the Streamlit app needs
```

## 4. Phases

Each phase ends with something you can check. Do them in order.

### V1. Make the project deployable (half a day)

- [ ] **Not done: needs your decision D2.** Commit the data once you have confirmed you may publish it:
- [x] Split the dependencies (5.1): done 2026-12-20. `requirements.txt` is the slim API list (30 pins: pandas, pyarrow, numpy, pydantic, groq, ftfy, python-dotenv, fastapi and what they need), `requirements-streamlit.txt` adds the Streamlit app, `requirements-dev.txt` adds the dataset download and the tests. `pyproject.toml` has `ui`, `build` and `dev` extras; the freeze script and `tests/test_requirements.py` follow.
- [x] The data path is `PROJECT_ROOT/data/processed`, with `PROJECT_ROOT` two folders above `src/recommender`, so the bundle must keep `src/` and `data/` in the same layout: `vercel.json` bundles exactly those two with `includeFiles`. Checked locally; **to confirm on Vercel** (a wrong path shows as a 503 from `/api/health`).
- [x] Function size, measured 2026-12-20 from the installed packages of `requirements.txt` on this Windows machine: **about 188 MB** (pyarrow 90, numpy 42, pandas 39). That is under the 250 MB limit with about 60 MB to spare; Linux wheels can differ, so **confirm in the first Vercel build**. Fallbacks are in 5.1.
- Done when: a clean checkout plus `pip install -r requirements.txt` runs `recommend()` from a script with no `.env` and no Streamlit installed.

### V2. The API (half a day to one day)

Add `api/index.py` with FastAPI, three routes, all JSON:

| Route | Does |
|---|---|
| `GET /api/health` | Returns `ok`, the dataset version and whether a key is set (a boolean, never the key). Used by the deploy check. |
| `GET /api/options` | Locations (`location_options`), budget bands with their rupee ranges (`budget_options`), the cuisine list, the allowed extras. All come from the dataset and `presentation.py`; do not copy them into JavaScript. |
| `POST /api/recommend` | Body is `Preferences`. Calls `recommend(...)` and returns `RecommendationResponse`. A validation error returns 422 with the model's own message, which already names the allowed values (P2-01, P2-02). |

Rules for this layer:
- Load settings and the dataset **once per instance** at module level, as `load_services()` does for Streamlit, so a warm request does not reload 1 MB of parquet.
- Reuse the existing logging setup including `RedactingFilter`; logs go to Vercel's log view, so no key-shaped text may reach them.
- Never return a stack trace. Map `DataUnavailableError` and `MissingCredentialsError` to a plain 503 message, and everything else to a generic 500.
- The response keeps the `source` and `fallback_reason` fields so the page can show the same "AI ranked" or "rule-based" badge and notice as today (`presentation.py` has the wording; expose it from the API or port the few strings).
- Done when: `TestClient` tests cover each route, the 422 path, the 503 paths and an outage (fake ranker raising a rate limit, expecting `source: fallback`), and the suite still passes.

### V3. The page (one day)

- [x] One form: location
- [x] Results: cards with rank
- [x] **All text from the API, and in particular
- [x] Loading state during
- [x] Adapt `app/styles.css`
- Done when: you can run a search end to end locally with `vercel dev` and every state above is seen once (AI result, fallback notice, relaxed filters, no results, API error).

### V4. Configure and deploy (half a day)

- [x] `vercel.json`: set `maxDuration`
- [x] Python 3.12 (`.python-version`).
- [ ] **Yours to do:** environment variables, set in the Vercel dashboard
- [x] Add `.vercelignore`
- [x] Run `python scripts/check_release.py` before every push
- [ ] **Yours to do:** re-import the repository in Vercel,
- Done when: the preview URL loads, `/api/health` says `ok`, and one real search returns AI picks.

### V5. Protect the quota (half a day)

The Groq allowance is **200,000 tokens a day for the whole organization**, about 30 uncached searches, and the same allowance serves your experiments and demos. A public site lets any visitor, or a script, spend it all, after which every search falls back to the rule-based ranking.

- [ ] **Yours to do:** keep Deployment Protection on until you have looked at the limit below on the live site (D1).
- [x] Add a small per-visitor limit (`src/recommender/limits.py`: 5 AI searches an hour per visitor, `WEB_AI_PER_HOUR`; over it, the page answers by rating and says so). The in-memory counter is per instance. The shared Upstash counter is written and unit-tested against a fake store, **not yet run against a real Upstash database**. Original wording:
- [x] Cap the request size: a body over 16,000 bytes gets a 413 before anything runs; the free text was already capped at 500 characters. Original wording:
- [x] Optional: a budget switch, named `WEB_AI_ENABLED=false` (not `USE_AI`): the site then answers every search from the data. Original wording:

### V6. Verify and document (half a day)

- [ ] Walk through `docs/demo.md` on the deployed URL (four scenarios; step 4 simulates an outage).
- [ ] Measure and record: cold-start time, warm-request time, function size, tokens per search.
- [x] README: the new "Web page and API (Vercel)" section and the Deploying notes are written; Architecture §10/§11 still describe only Streamlit. Original wording:
- [ ] Add a rollback note: Vercel keeps previous deployments, so rolling back is "promote the previous deployment" in the dashboard.

## 5. Constraints specific to Vercel and how each is handled

| Constraint | Effect here | Handling |
|---|---|---|
| Function size limit (250 MB unzipped) | pandas + pyarrow + numpy are large; Streamlit would blow it | Slim `requirements.txt` (5.1); measure in V1 |
| Read-only filesystem (only `/tmp` writable) | Nothing in the app writes files; the result cache is in memory | None needed; keep it that way |
| No shared memory between instances | The in-memory `ResultCache` is per instance, so repeat searches may miss the cache and cost tokens | Accept at first; an Upstash cache is a later option |
| Cold starts | First request after idle imports pandas and loads the parquet *(measure; likely 1 to 3 s)* | Module-level loading; mention in the demo |
| Default function time limit | An AI search can take 5 to 15 s with retries | `maxDuration` of 60 s in `vercel.json` |
| Shared Groq allowance | See V5 | Rate limit, fallback keeps working |
| Logs are stored by Vercel | Search text could land in logs | `LOG_FREE_TEXT` stays off; `RedactingFilter` stays on |

### 5.1 Keeping the function small

The Streamlit app needs `streamlit` and its many dependencies; the API does not. The slim runtime list is `groq`, `numpy`, `pandas`, `pyarrow`, `pydantic` (with `pydantic_core`), `python-dotenv`, `fastapi` and their direct dependencies. If this is still over the limit *(measure)*:

1. Drop `pyarrow` from the function: store the dataset as a compressed pickle or CSV that pandas reads without it. It is a 1 MB file and 12,459 rows, so any format works; this would need a build-script change and a new data version, so treat it as a last resort.
2. Or replace pandas in the request path with plain Python lists, which is a larger change to `data.py` and `filtering.py`.

## 6. Risks

| Risk | Likelihood | Effect | Mitigation |
|---|---|---|---|
| Function bundle exceeds the size limit | Medium | Deploy fails | V1 measures it first; fallbacks in 5.1 |
| Public site drains the shared Groq quota | High if public | AI picks stop for everyone, including your own testing | V5; keep protection on until then |
| Dataset licence is unclear | Unknown | Cannot publish the parquet | D2; private repository meanwhile |
| Frontend mis-renders model text as HTML | Low if the rule is followed | Script injection | `textContent` only; add a test with a `<script>` string in a name and an explanation |
| Cold starts feel slow in a demo | Medium | Poor first impression | Warm the site before demoing; record the number in V6 |
| Behaviour drifts between Streamlit and the web page | Medium | Two interfaces say different things | Both call `recommend()`; copy strings from `presentation.py`, do not rewrite them |

## 7. What is deliberately not in this plan

User accounts, saved searches, a database, analytics, and a custom domain. Each can be added later without changing the API shape.

## 8. Effort summary

| Phase | Estimate |
|---|---|
| V1 Make deployable | 0.5 day |
| V2 API | 0.5 to 1 day |
| V3 Page | 1 day |
| V4 Configure and deploy | 0.5 day |
| V5 Protect the quota | 0.5 day |
| V6 Verify and document | 0.5 day |
| **Total** | **3.5 to 4 days** |

Not verified: everything about Vercel's actual behaviour (limits, bundling, cold start) is from general knowledge and not tried here. Check Vercel's current Python runtime documentation when starting V1, because its limits and entrypoint rules have changed over time.
