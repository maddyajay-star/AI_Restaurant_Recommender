# Deployment plan: Vercel

Status: **plan only, nothing built or deployed.** Every size, time and limit below that is marked *(measure)* is an estimate to confirm in Phase V1, not a fact.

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

- [ ] Decide D2. Then commit the data: `git add -f data/processed/restaurants.parquet data/processed/data_report.json`. `.gitignore` excludes them today, so **a fresh clone, Streamlit Cloud or Vercel would all show "data not built" without this step.**
- [ ] Split the dependencies (5.1): Vercel installs from the root `requirements.txt`, so that file must be the slim runtime list. Move `streamlit` to `requirements-streamlit.txt`, and keep `requirements-dev.txt` for tests. Update `scripts/freeze_requirements.py`, `pyproject.toml` extras, the README quick start and `tests/test_requirements.py` to match.
- [ ] Confirm the data loads from a path inside the deployed bundle. `load_dataset()` has a default path relative to the project; check it resolves from `api/index.py` on Vercel, where the working directory differs.
- [ ] Work out the real function size: install the slim list into a clean folder and measure it *(measure)*. Pandas, numpy and pyarrow together are the heavy part and may approach Vercel's limit of 250 MB unzipped; if so, see the fallback in 5.1.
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

- [ ] One form: location (searchable select), budget, cuisines (multi-select), minimum rating, include unrated, extras, free-text wish. Same fields and defaults as `streamlit_app.py`.
- [ ] Results: cards with rank, name, rating and votes, cost, place, cuisines, the explanation, an "inferred" mark for matches the data only implies, the relaxations banner, the source badge, the few-results note and clickable suggestion chips (`suggestions_with_actions`).
- [ ] **All text from the API, and in particular model-written explanations, goes in with `textContent`, never `innerHTML`.** This is the same rule the Streamlit app follows with `md_escape`; the model's output is untrusted.
- [ ] Loading state during the 5 to 10 seconds an AI search takes, a disabled submit button while one is running, and a clear message on failure.
- [ ] Adapt `app/styles.css` and the Stitch design for the static page; check a phone-width layout.
- Done when: you can run a search end to end locally with `vercel dev` and every state above is seen once (AI result, fallback notice, relaxed filters, no results, API error).

### V4. Configure and deploy (half a day)

- [ ] `vercel.json`: set `maxDuration` for `api/index.py` (60 s is plenty; an AI search takes about 6 s and the runner retries a rate limit), and bundle the data with `includeFiles` for `data/**` and `src/**` if the default bundling misses them *(measure)*.
- [ ] Python 3.12 (`.python-version` or `requires-python` in `pyproject.toml`).
- [ ] Environment variables, set in the Vercel dashboard for Production and Preview, never in the repository: `GROQ_API_KEY`, `REQUIRE_GROQ_API_KEY=true`, and leave `LOG_FREE_TEXT` unset. Use a **separate Groq key for Vercel** so it can be rotated without touching the local one.
- [ ] Add `.vercelignore` for `tests/`, `data/raw/`, `data/eval/`, `docs/`, `.venv/` and `app/` to keep the bundle small.
- [ ] Run `python scripts/check_release.py` before every push (the pre-commit hook does this once enabled with `git config core.hooksPath .githooks`).
- [ ] Re-import the repository in Vercel, framework preset "Other", no build command, output directory `public`.
- Done when: the preview URL loads, `/api/health` says `ok`, and one real search returns AI picks.

### V5. Protect the quota (half a day)

The Groq allowance is **200,000 tokens a day for the whole organization**, about 30 uncached searches, and the same allowance serves your experiments and demos. A public site lets any visitor, or a script, spend it all, after which every search falls back to the rule-based ranking.

- [ ] Keep Deployment Protection on until this step is done (D1).
- [ ] Add a small per-visitor limit (for example 5 AI searches an hour per IP, over the limit the page still answers with the rule-based ranking, never an error). Vercel instances do not share memory, so a real limit needs shared storage: Upstash Redis or Vercel KV (D5).
- [ ] Cap the request size: `free_text` is already limited in the model; also limit the JSON body.
- [ ] Optional: a daily budget switch (`USE_AI=false` environment variable) so you can turn AI off without a redeploy of code.

### V6. Verify and document (half a day)

- [ ] Walk through `docs/demo.md` on the deployed URL (four scenarios; step 4 simulates an outage).
- [ ] Measure and record: cold-start time, warm-request time, function size, tokens per search.
- [ ] Update the README "Deploying" section and Architecture §10/§11 (deployment) to describe the Vercel route.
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
