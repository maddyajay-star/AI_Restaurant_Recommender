# Implementation Plan: AI-Powered Restaurant Recommendation System

Based on [ProblemStatement.md](ProblemStatement.md) and [Architecture.md](Architecture.md). Section numbers below ("§5.3") refer to Architecture.md.

| | |
|---|---|
| Date | 2026-12-13 |
| Scope | Bangalore only (confirmed) |
| Stack | Python 3.11+, pandas, Groq Python SDK (`openai/gpt-oss-120b`) from Phase 3, Streamlit (confirmed) |
| LLM provider | Claude (set up in Phase 0) through Phase 2. Groq replaces it in Phase 3, where the LLM ranks and explains. Decided 2026-12-13 |
| Edge cases | [edge-case.md](edge-case.md), referenced by ID (e.g. P2-21) |
| Estimated effort | About 8–11 working days for one developer (rough; see the table in section 2) |

---

## 1. Approach

The plan builds the system from the data outward, so each phase ends with something that runs:

1. **Data first.** The dataset's quirks (text ratings, comma costs, duplicates, Bangalore-only coverage) affect every later phase, so they are confirmed before any logic is written.
2. **A working recommender without AI next.** Filtering and the deterministic fallback ranking come before the LLM. This gives a baseline to compare the LLM against and a safety net when the API fails.
3. **The LLM on top.** The LLM (on Groq) ranks the candidates and explains each pick. The code checks its output before anything reaches the user.
4. **UI, evaluation and polish last.** The UI can start in parallel with the LLM work, because the fallback ranking already returns results.

## 2. Phases at a glance

| Phase | Goal | Main output | Effort |
|---|---|---|---|
| 0. Setup and decisions | Resolve open questions, scaffold the project | Repo skeleton, confirmed scope | 0.5 day |
| 1. Data ingestion | Clean, de-duplicated dataset on disk | `restaurants.parquet`, `data_report.json` | 1–2 days |
| 2. Filtering and baseline | Recommendations without AI | `recommend()` with fallback ranking, CLI | 1–2 days |
| 3. LLM integration | Ranked picks with AI explanations | `llm.py`, validated `RecommendationResult` | 2 days |
| 4. User interface | Usable app end to end | Streamlit app | 1–2 days |
| 5. Evaluation and tuning | Evidence that results are correct and good | Evaluation set, results, tuned settings | 1–2 days |
| 6. Hardening and delivery | Ready to demo and hand over | README, demo script, final checks | 1 day |

```mermaid
flowchart LR
    P0["Phase 0<br/>Setup"] --> P1["Phase 1<br/>Data ingestion"]
    P1 --> P2["Phase 2<br/>Filtering and baseline"]
    P2 --> P3["Phase 3<br/>LLM integration"]
    P2 --> P4["Phase 4<br/>User interface"]
    P3 --> P5["Phase 5<br/>Evaluation and tuning"]
    P4 --> P5
    P5 --> P6["Phase 6<br/>Hardening and delivery"]
```

Phases 3 and 4 can run in parallel: the UI is built against the Phase 2 baseline and picks up AI explanations when Phase 3 lands.

---

## Phase 0: Setup and decisions

**Goal:** settle the open questions from Architecture §13, and create a project skeleton that installs and runs.

**Decisions to confirm before coding**

- [x] Scope: Bangalore only. "Location" means a Bangalore locality or area (§3). Confirmed 2026-12-13.
- [x] Stack: Python and Streamlit. Confirmed 2026-12-13.
- [ ] Agree a development API budget. With Groq (see Phase 3), one full evaluation run of about 30 scenarios costs roughly $0.10, so rate limits matter more than cost.

**Tasks**

- [ ] Create the folder layout from §9 (`data/`, `scripts/`, `src/recommender/`, `app/`, `tests/`).
- [ ] Add `pyproject.toml` with dependencies: `pandas`, `pyarrow`, `huggingface_hub`, `ftfy`, `pydantic`, `anthropic`, `streamlit`, `python-dotenv`, `pytest`.
- [ ] Add `.gitignore` covering `data/raw/`, `.env` and virtual environments.
- [ ] Add `.env.example` listing every setting in §10, with no real values.
- [ ] Add `src/recommender/config.py`, which reads settings from the environment with the defaults in §10.
- [ ] Set up API credentials for local development: run `ant auth login`, or put `ANTHROPIC_API_KEY` in `.env`.
- [ ] Initialise git and make the first commit.

**Done when**

- `pip install -e .` succeeds and `pytest` runs (with zero tests).
- A one-line script that calls Claude with a trivial prompt returns a reply. This confirms the credentials work.
- The decisions above are written down, for example at the top of `README.md`.

Phase 0 set up Claude (`anthropic`, `ant auth login`, `scripts/smoke_test_llm.py`). They stay in place through Phase 2, which makes no LLM calls. The switch to Groq replaces them at the start of Phase 3.

---

## Phase 1: Data ingestion

**Goal:** turn the raw 574 MB CSV into a clean, de-duplicated Parquet file, and confirm the dataset facts in §3. See §5.1.

**Tasks**

- [x] `scripts/build_dataset.py`: download `zomato.csv` with `huggingface_hub` to `data/raw/`. Skip the download if the file is already there. Pin the download to `HF_DATASET_REVISION`. If the schema has changed, stop and list the missing columns.
- [x] Load only the needed columns (§3, "Columns used"). Leave out `menu_item`, and leave out `reviews_list` unless review snippets are enabled. Always read the file as UTF-8.
- [x] Write the cleaning functions in `src/recommender/data.py`, so they can be tested:
  - [x] `parse_rating("4.1/5") → 4.1`; `"NEW"`, `"-"` and empty values → `None`
  - [x] `parse_cost("1,200") → 1200`
  - [x] Split comma-separated fields into lists: `cuisines`, `rest_type`, `dish_liked`
  - [x] Convert `"Yes"` / `"No"` to booleans
  - [x] Repair encoding damage in `name` and `address` with `ftfy`
- [x] De-duplicate on normalized (`name`, `address`), or on (`name`, `location`) when the address is missing. Keep the row with the most votes (ties: higher rating, then first row). Merge both `listed_in(type)` and `listed_in(city)` into lists, so a restaurant can still be found under every area it was listed in.
- [x] Derive the extra fields:
  - [x] `restaurant_id` (stable hash)
  - [x] `tags` (`quick_service`, `family_dining`, `delivers`, `table_booking`)
  - [x] `review_snippets` (optional, behind `INCLUDE_REVIEW_SNIPPETS`)
- [x] Look at the cost distribution and set the budget band limits (`BUDGET_LOW_MAX`, `BUDGET_MEDIUM_MAX`). Record why you chose them. Then derive `budget_band`.
- [x] Write `data/processed/restaurants.parquet`.
- [x] Write `data_report.json` with:
  - row counts before and after de-duplication
  - null rates per column
  - the distinct `location` and `listed_in(city)` values
  - the rating distribution, including how many restaurants are unrated
  - cost percentiles
  - the dataset version (a hash of the processed file), used in result-cache keys
- [x] `tests/test_cleaning.py`: tests for every parser and edge case, plus de-duplication on a small hand-made DataFrame. Cover cases P1-01 to P1-50 in [edge-case.md](edge-case.md).

Done 2026-12-13. Results and the chosen budget bands are in the README ("What the data report found", "Budget bands") and Architecture.md §3 and §5.1. The download, structure check, report and file writing live in `src/recommender/ingest.py`, so they can be unit-tested; `scripts/build_dataset.py` is a thin command line around them.

**Done when**

- The script runs from a clean checkout and produces both files.
- `data_report.json` confirms or corrects each assumption in §3: Bangalore-only coverage, non-numeric ratings, comma costs, duplicates. Update Architecture.md wherever an assumption was wrong.
- No rating or cost value fails to parse without being counted in the report.
- Cleaning tests pass.

---

## Phase 2: Filtering and baseline recommender

**Goal:** a working recommender with no AI. It filters, relaxes constraints when needed, pre-ranks, and returns the top N with template explanations. See §5.3 steps 1–3, and the fallback in §7. It makes no LLM calls; the Claude setup from Phase 0 is left as it is.

**Tasks**

- [x] `src/recommender/models.py`: Pydantic models `Preferences`, `Restaurant`, `Recommendation`, `RecommendationResponse` (picks, summary, relaxations, `source` = `"ai"` or `"fallback"`).
- [x] `data.py`: load the Parquet file once and cache it. Add helpers that list the localities and cuisines for the UI dropdowns.
- [x] `filtering.py`:
  - [x] Hard filters for location, budget, cuisine and minimum rating, including the `include_unrated` option
  - [x] Location matching: case-insensitive exact match on locality or area. "Bangalore" and "Bengaluru" mean anywhere. Unknown names get up to three closest-match suggestions
  - [x] Relaxation in the fixed order: rating −0.3 (at most twice), then the next budget band up, then the wider area. Never relax cuisine. Record each relaxation for the whole search, and as a caveat on each restaurant that misses the original limits.
  - [x] Vote-weighted pre-rank score, with a capped boost for matching extras tags. Unrated restaurants go after all rated ones. Ties are broken by votes, then name, then ID
  - [x] At most 2 branches of the same chain among the candidates
  - [x] Cap the result at `CANDIDATES_K`
- [x] `fallback.py`: top N by score, with explanations built from a template ("Rated 4.3 from 1,200 votes; serves North Indian; ₹600 for two").
- [x] `service.py`: `recommend(prefs) -> RecommendationResponse`. For now it always uses the fallback.
- [x] Handle the three early exits: a city other than Bangalore, an unknown location name, and no candidates even after relaxing (§7).
- [x] A small development CLI (`scripts/recommend_cli.py`) that takes preferences as arguments and prints the results.
- [x] `tests/test_filtering.py`: each filter, each relaxation step and its order, per-restaurant caveats, the scoring formula, unrated ordering, the chain limit, and all three early exits. Cover cases P2-01 to P2-40 in [edge-case.md](edge-case.md).

Done 2026-12-13. Three additions to §5.3, all recorded in Architecture.md:
- After relaxing, steps that turned out not to be needed are undone.
- Exact matches rank before relaxed ones, and restaurants located in the place rank before ones only listed under it.
- A locality's areas are those that list at least 25% of its restaurants.

The service also returns a fourth early exit, `unknown_cuisine`, for P2-15 and P2-17.

**Done when**

- `python scripts/recommend_cli.py --location Koramangala --budget medium --cuisine Italian --min-rating 4.0` prints 5 sensible results.
- A deliberately strict query shows the relaxations that were applied.
- Filtering tests pass.

---

## Phase 3: LLM integration

**Goal:** the LLM, `openai/gpt-oss-120b` on Groq, ranks the candidates and explains each pick. Its output is validated and merged with dataset facts, and the baseline takes over on any failure. See §5.3 step 4 and §5.4. The phase starts by switching the LLM provider from Claude to Groq.

**Tasks**

- [x] Switch the LLM provider to Groq (decided 2026-12-13):
  - [x] `pyproject.toml`: add `groq`, remove `anthropic`.
  - [x] `config.py`: read `GROQ_API_KEY` in place of `ANTHROPIC_API_KEY`. An empty value counts as unset, and the key is never printed. Set the `LLM_MODEL` default to `openai/gpt-oss-120b`. Limit `LLM_EFFORT` to `low`, `medium` or `high`, the `reasoning_effort` values that GPT-OSS models accept. Keep the timeout (60 s) and retry limit (1). Remove the `ant auth login` path. Update `tests/test_config.py`.
  - [x] `.env.example`: list `GROQ_API_KEY` and the new defaults. The local `.env` already holds the key.
  - [x] Rewrite `scripts/smoke_test_llm.py` to make one Groq call, mapping `AuthenticationError`, `PermissionDeniedError`, `RateLimitError`, `APITimeoutError` and `APIConnectionError` to clear messages.
  - [x] Update the README (decisions table, credentials) and Architecture.md (§1, §4, §5.4, §8, §10, §12) for Groq.
- [x] `prompting.py`:
  - [x] A system prompt that stays the same for every request: role, candidates-only rule, ranking order, explanation rules, labelling of inferred fits, output size (§5.3)
  - [x] `build_user_message(prefs, relaxations, candidates)`, with labelled JSON blocks for each. User free text goes inside the preferences block, as data.
- [x] `llm.py`:
  - [x] Output schema `RankedPick` and `RecommendationResult` (§5.4). Set `extra="forbid"` and give every field no default: Groq's strict mode needs every field required and `additionalProperties: false`.
  - [x] A client call with `client.chat.completions.create(...)` using:
    - `model="openai/gpt-oss-120b"`
    - the system prompt and user message as `messages`
    - `response_format={"type": "json_schema", "json_schema": {"name": "recommendation_result", "strict": True, "schema": RecommendationResult.model_json_schema()}}`
    - `reasoning_effort="medium"`, set explicitly
    - `include_reasoning=False`
    - `max_completion_tokens` of about 8000, which leaves room for reasoning tokens
  - [x] Read the model, effort, timeout (60 s) and retry limit (1) from config, and pass the timeout and retry limit to `Groq(...)`. The SDK defaults are 60 s and 2 retries; 1 retry keeps the worst-case wait near 2 minutes.
  - [x] Treat any `finish_reason` other than `"stop"` as a failed call. `"length"` means the JSON was cut off. Groq has no server-side refusal fallback, so a declined or empty answer also goes to the deterministic fallback.
  - [x] Parse `message.content` with `RecommendationResult.model_validate_json`. Validate even in strict mode: a parse error counts as failed validation.
  - [x] On `RateLimitError` (HTTP 429), use the fallback straight away. Don't make the UI wait for `retry-after`.
- [x] Validate and merge (§5.4):
  - [x] Drop picks with unknown or duplicate IDs
  - [x] Keep at most one branch of each chain, unless there are not enough other picks
  - [x] Sort by rank, then by the order returned, and re-number
  - [x] Retry once if fewer than half the requested picks survive, then use the fallback
  - [x] If any pick was dropped, replace the AI summary with a template summary
  - [x] Join each pick to dataset facts and attach its relaxation caveats
- [x] `service.py`: send requests through the LLM path, and use the fallback on API errors, rate limits, timeouts, truncated or empty answers, or failed validation. Set `source` accordingly.
- [x] Add an in-memory result cache (256 entries, least recently used). Key it on the normalized preferences plus the dataset version, prompt version, model and reasoning effort. Never cache fallback results.
- [x] Log each call: the preferences, candidate count, input and output tokens from `response.usage` (check the field names against a real response; reasoning tokens count as output), how long it took, and whether the fallback was used. Never log credentials.
- [x] `tests/test_llm_validation.py`: use recorded or fake Groq responses covering valid output, unknown IDs, duplicates, too few picks, invalid JSON, `finish_reason="length"`, an empty answer and a 429. Cover the other cases from P3-01 to P3-31 in [edge-case.md](edge-case.md) as well. First rewrite the cases that assume Claude, such as the refusal stop reason and the server-side fallback, for Groq. These tests make no API calls.

Done 2026-12-13 (354 tests pass, none of them makes a network call). Differences from the plan, all recorded in Architecture.md:
- **Retries are made by the app, not the SDK.** The client is created with `max_retries=0`, because the SDK would wait out `retry-after` on a 429. `GroqRanker.rank` retries a timeout, a dropped connection or a 5xx up to `LLM_MAX_RETRIES` times and never a 429, 400, 401 or 403. A truncated, empty or invalid answer, or too few valid picks, is retried once more by the service, without transport retries.
- **Hard deadline per call.** The SDK's timeout applies to each socket read, not to the whole call. One live run sat in a single call for about 12 minutes before ending as a connection error (the cause was not found; a server that keeps trickling bytes reproduces the symptom locally). Each call now runs in a worker thread and is abandoned after the timeout plus 2 s. Worst case for a request: about 3 minutes.
- **The strict schema is flattened** by `strict_json_schema` (no `$ref`, titles or defaults) instead of passing `model_json_schema()` directly, and has **no `caveats` field**. Caveats come from the data, so the model cannot drop or invent one.
- **Tags carry their own label.** The prompt data says "family dining (guessed from restaurant type)" instead of `family_dining`, because the model ignored the labelling rule when it saw raw tag names.
- **Extra modules and settings:** `validation.py` (validate and merge, text tidying, number check), `cache.py`, `LLM_MAX_COMPLETION_TOKENS` and `LOG_FREE_TEXT`. The response has `fallback_reason`, `usage` and `from_cache`. Account and request errors (401, 400, 413, unexpected) are logged at ERROR; outages and rate limits at WARNING.
- **Tests:** `test_llm_validation.py` (parsing, error mapping, retries, validate and merge), `test_ai_service.py` (fake ranker: AI path, every failure ending in the fallback, cache, logging) and `test_prompting.py`. `tests/conftest.py` blocks the network for the whole suite. `scripts/check_scenarios.py` is the live acceptance check.

Findings to carry into Phase 5:
- **The free tier allows 8,000 tokens a minute, and one request is 5,000–7,500 tokens**, so only one uncached AI request per minute fits. A second gets a 429 and falls back at once. Options: a paid plan, `LLM_EFFORT=low` (a third of the output tokens, but weaker at the labelling rules), or a smaller `CANDIDATES_K`. Decide with the evaluation set.
- **Unsupported claims are reduced, not removed (P3-17).** In the live runs the model sometimes put an unsupported claim in an explanation or summary: once a wrong area for a pick ("located in Koramangala 6th Block" for a BTM restaurant), once "ideal for a birthday dinner" and "family-friendly vibe" in a summary. The card's facts always come from the data, so the card itself was right. Phase 5 should count these (P5-05).
- **The numbers in the live explanations matched the data** (no warnings from the number check in the final run).

**Done when**

- `python scripts/smoke_test_llm.py` gets a reply from Groq with the key in `.env`.
- Five hand-picked scenarios return AI-ranked picks. Every pick is a real candidate, and each explanation refers to the user's preferences.
- With `GROQ_API_KEY` removed, a forced timeout or a simulated 429, the app returns fallback results instead of an error.
- Validation tests pass without network access.
- Token usage per call has been logged, so the cost estimate in §12 can be checked against real numbers.

---

## Phase 4: User interface

**Goal:** a Streamlit app that collects the preferences in §5.2 and displays the results as in §5.5. It can start once Phase 2 is done.

**Tasks**

- [x] `app/streamlit_app.py` with an input form:
  - [x] Location dropdown (localities plus "Anywhere in Bangalore")
  - [x] Budget radio buttons showing the ₹ ranges
  - [x] Cuisine multi-select
  - [x] Minimum-rating slider and "include unrated" checkbox
  - [x] Checkboxes for extras, plus a free-text box
- [x] A progress indicator while the request runs.
- [x] A results view:
  - [x] Banner listing relaxed constraints
  - [x] AI summary
  - [x] One card per pick showing name, cuisine, rating with votes, cost for two, type, locality, explanation and caveats
- [x] A note when results came from the fallback ("AI explanations unavailable; ranked by rating").
- [x] Messages for "city not covered" and "no matches", with suggestions.
- [x] A footer noting that the data is a snapshot and covers Bangalore only (§13).

Done 2026-12-13 (430 tests pass, none makes a network call). The page was built from six Stitch screens (pasted HTML) as native Streamlit components plus a fixed style sheet. All text from the model or the dataset goes through `presentation.md_escape`; the only HTML is the style sheet and the progress view. How it was checked:
- **Headless** (`tests/test_app.py`, Streamlit's `AppTest`, 37 tests): form defaults and options, the choices reaching the request, AI and fallback results, fewer than 5 results, missing values, two branches of one name, relaxation banner, no-match and early-exit states with their buttons, error paths (no stack trace, no key, no path on the page), separate sessions, and the HTML guard. The escaping, link and HTML guards were mutation-checked (each fails when its protection is removed).
- **Every location in the real data** (94 options, no key): each search gives cards, no exception, no "None" or "nan".
- **A real browser** (Chrome, headless, at 1440 and 390 px): layout, progress view, hostile text, very long names, the suggestion button, and that editing the form does nothing until Find is pressed. **One real search through the real app**: Groq answered in 7.3 s (8.3 s from click to cards), five AI picks, no notice, no error on the page, no key in the log.
- **Not checked:** Firefox, Safari and a real phone; double-clicking Find in a browser (the cache behind it is tested); the narrow-screen layout beyond screenshots.

Differences from the Stitch designs (the backend has no data for these, so they were not built):
- **Not built:** the "Dining Vibe" choices, rating chip buttons, "96% match" figures, restaurant photos, the About and Methodology footer links, and the invented caveats ("Popular spot", "~4 km"). Budget is a radio group labelled "Low · up to ₹300", "Medium · ₹301–700", "High · over ₹700", not "Budget / Fine / Upscale". Inferred matches are grey chips with an info icon, not dashed outlines. The suggestions in the no-match state come from the data (`no_match_suggestions`), not a fixed list of three.
- **Mobile:** Streamlit cannot choose a layout by screen size, so the collapsible preferences card is not reproduced. The columns stack, form first, and the progress view and results appear directly under the Find button. An earlier version put results above the form; that was dropped because a visitor pressing Find at the bottom of the form saw nothing change.
- **The form is not disabled** while a request runs (Streamlit cannot do that inside a form). A second press starts a second request, answered from the cache if the preferences match.
- **The preferences panel** stays in view while results scroll only when the window is at least 920 px high; on shorter windows it scrolls with the page.
- **Fonts** (Inter, Fraunces) are loaded by the visitor's browser from Google Fonts. This is the only outside request the page makes.

Found only in the browser, and fixed (each is now an edge case):
- **P4-20:** backslash escapes do not stop Streamlit linking `http://…`, `www.…` and e-mail addresses, so a model could put a clickable link on the page. `md_escape` now adds a zero-width space where a link would start.
- **P4-21:** a replaced container keeps its old children, so the previous results stayed on screen, dimmed, during a new search. The progress view is now a single element.
- Streamlit adds 1 rem of padding below headings and cancels it with a negative margin, so a rule that removes the padding shortens the box by 1 rem. The style sheet keeps that padding.
- `client.showErrorDetails = false` (in this plan and in Architecture §7) is deprecated and means "show the stack trace". The setting is `"none"`; documents corrected.
- `streamlit>=1.68,<2` is now required (theme fonts and palette, keyed containers, badges, icons).

**Done when**

- A user can go from preferences to results in the browser for any locality in the dataset.
- Every card shows all five fields the problem statement requires: name, cuisine, rating, estimated cost and AI explanation.
- The fallback, no-match and city-not-covered states have each been checked by hand.
- The manual checks P4-01 to P4-21 in [edge-case.md](edge-case.md) pass.

---

## Phase 5: Evaluation and tuning

**Goal:** show that the recommendations are correct and useful, then tune settings based on measurements. See §11 and §12.

**Tasks**

- [x] Write 20–30 preference scenarios in `tests/eval/`. Cover:
  - common requests
  - strict requests that need relaxing
  - requests built around extras ("family-friendly", "quick service")
  - free text the tags don't cover
  - unrated restaurants
  - a city that isn't covered
  - the adversarial scenarios in P5-09 of [edge-case.md](edge-case.md), such as prompt injection and wishes the data can't confirm
- [x] An evaluation script that runs every scenario and checks each result automatically:
  - [x] All picks are real candidates (target: 100%)
  - [x] Hard constraints are met, or the relaxation is reported (target: 100%)
  - [x] Explanations mention the requested extras
  - [x] Inferred fits are labelled as inferred
- [x] Record the token usage, cost and response time for each scenario. Pace the runs to stay inside the account's Groq rate limits (see section 4).
- [x] Compare the AI ranking with the Phase 2 baseline, by hand, on 10 scenarios. Note where the AI is better or worse. (`tests/eval/ai_vs_baseline.md`)
- [ ] Experiments to run, changing one setting at a time:
  - [x] `reasoning_effort` `low` vs `medium`: quality vs speed and cost. **Run 2026-12-19, 9 core scenarios, one run each** (see the note below).
  - [x] `openai/gpt-oss-120b` vs `openai/gpt-oss-20b`: quality vs speed and cost
  - [x] `CANDIDATES_K` of 15 vs 25. **Run 2026-12-19, 9 core scenarios, one run each.**
  - [x] Review snippets on vs off, for the extras scenarios. **Run 2026-12-19, all 7 scenarios, one run each** (see the note below): no sign that they help.
  - [x] Prompt wording changes for any failures found (prompt version 2; checked on `gpt-oss-20b` and on one `gpt-oss-120b` scenario, see the note)
- [x] Write the chosen settings into config, with a short note on why. The defaults stay (`gpt-oss-120b`, effort `medium`, K = 25, no snippets); the note is in `.env.example` and below.

**Done 2026-12-13, with the experiments above still open** (514 tests pass, none makes a network call). The evaluation code is `src/recommender/evaluation.py` and `scripts/run_eval.py`; the scenarios, the check descriptions and the saved runs are in `tests/eval/`.

*What was built.* 27 scenarios (9 of them "core"; 3 end before any LLM call). 23 checks per answer, each hard (must pass everywhere), zero (target zero, every failure read by hand) or soft (a rate). The runner is paced to the token-per-minute limit, saves after every scenario, resumes, waits out a per-minute limit, and stops cleanly at the daily one. It prints total tokens and the estimated cost. `--recheck` runs improved checks on saved answers without an API call. `--compare` and `--side-by-side` print tables. A test (`test_every_scenario_holds_on_the_real_data`) fails if a rebuilt dataset changes what a scenario expects (P5-02), and the checks themselves were mutation-tested.

*Results with the shipped model* (`gpt-oss-120b`, medium, K = 25, prompt version 1; `base`: 24 scenarios, 21 with an LLM call; S25 to S27 were not reached, see below):
- **Both 100% targets met:** every pick is a real candidate (21/21) and every pick meets the user's limits or the response reports the relaxation, with a caveat on the pick (21/21). So are the other hard checks: number of picks (never padded, 2 and 1 for the "fewer than five" scenarios), the card facts equal the data, no ids in the text, the early exits make no LLM call. The rule-based baseline passes every hard check (24/24). `gpt-oss-20b` meets the two targets in all 24 of its runs but not the pick count (below).
- **Text quality is the weak part.** Claims the data cannot support in 6 of 21 scenarios ("laptop-friendly (inferred)" with invented reasons, "ambience", "vibe", "suitable for an anniversary"); a wish the data cannot confirm was said to be unconfirmable in only 1 of 5 scenarios; one family claim without an "inferred" label (S15); and two texts that did not belong to the answer: an explanation about another restaurant (S12) and a summary naming a restaurant that was not shown (S17).
- **Found by the evaluation, fixed in code:** (1) the text under a card was about another restaurant (card "Dock Frost'd", text "9D Foods"), in both models; and a summary named a restaurant that was not shown. Validation now replaces such an explanation with the template and such a summary with the template summary (Architecture 5.4, steps 5 and 8; P5-12). (2) The number check read "4.2 ratings" as "2 votes" and "₹301–700" as a wrong price, and could not accept "over 1,500 votes" (P5-11). (3) A 413 "request too large (TPM)" for a 3,700-token prompt is a per-minute limit, not a prompt problem; it is now a `rate_limit` (P5-14).
- **Cost and time** (21 requests): average 3,044 tokens in (1,143–4,375), 2,274 out (709–3,236, of which 1,790 reasoning), 5.7 s (2.4–8.1 s). 111,675 tokens, about $0.055 at Groq's prices, so **$0.0026 a request**. At about 5,300 tokens a request (6,100 with 25 candidates), the free tier's 200,000 tokens a day is about **33 to 38 uncached requests a day**, and 8,000 a minute is one a minute (§12).

*Prompt version 2* (rule 4 reworded; new rules 5 and 6; `matched_preferences` limited to what the user asked for) addresses the v1 failures. **It is verified only on `gpt-oss-120b` scenario S01 (all checks passed) and on `gpt-oss-20b` (15 scenarios: wrong-restaurant text and number errors fell, the model followed the "say the data doesn't say" rule only some of the time).** It has not been shown to help or to harm the shipped model on the other scenarios. Run the command below first thing when the quota is back; if the pick counts or the text get worse, set `PROMPT_VERSION` and `SYSTEM_PROMPT` back to version 1 (the cache key follows the version).

*`gpt-oss-120b` against `gpt-oss-20b`* (prompt 1, the 9 core scenarios, one run each): the 20b model is faster (3.7 s against 6.6 s) and cheaper per token ($0.0149 against $0.0273), but uses more output tokens (2,875 against 2,588), and was less reliable: explanation of another restaurant in 3 of 9 (1 of 9 for 120b), wrong numbers in 3 of 9 (1 of 9). With prompt 2 on 15 scenarios it returned fewer than 5 picks in 3 (and in 3 of 6 repeat runs), invented an id once ("r_13thfloor"), and fell back once after three 413s. Same picks as 120b in 91% of places, same first pick in 78%. **120b stays the default.**

*Variance (P5-01)*, measured on `gpt-oss-20b` only: the same prompt, settings and three scenarios, three runs: 64% of the places and the same first pick in 33% of the comparisons. The checks look at properties, not at an order. Not measured for 120b.

*By hand, AI against the baseline* (10 scenarios, `tests/eval/ai_vs_baseline.md`): better on 4 (it weighs a rating against its votes, stays in the area and the budget, explains relaxations), the same on 4 (two of them with worse text), mixed on 1, worse on 1 (the wrong-restaurant text). The text is where it loses.

*Not run, because the key's allowance for `gpt-oss-120b` was spent* (199,888 of 200,000 tokens in the rolling day after `base` and one `v2` scenario): `low` against `medium` effort, K = 15, review snippets, S25 to S27 under prompt 1, `v2` on the other 14 scenarios, and a repeat for variance. The commands, all resumable:

```
python scripts/run_eval.py --name v2 --scenarios S01,S03,S04,S06,S10,S11,S12,S13,S14,S15,S17,S23,S25,S26,S27
python scripts/run_eval.py --name v2_low --effort low --scenarios core
python scripts/run_eval.py --name v2_k15 --k 15 --scenarios core
python scripts/run_eval.py --name v2_snip --snippets data/eval/restaurants.parquet --scenarios S03,S04,S05,S10,S11,S12,S25
python scripts/run_eval.py --compare v2 v2_low v2_k15 v2_snip
```

Each takes an estimated 36,000 to 90,000 tokens; the allowance is about 200,000 a day. The runner stops by itself at the limit.

*The evaluation uses the key the app uses.* The `base` run took the key to the daily limit, so the app answered every search with the rule-based ranking until the allowance came back (it does so without an error).

*Second attempt at the open experiments (2026-12-13, about 80 minutes after the first run, with a new key).* It did not get far: the new key belongs to **the same Groq organization**, and the allowance is per organization, so it is shared by every key. Groq's reply was `Limit 200000, Used 197915, Requested 6817. Please try again in 34m4s`. That wait is exactly the shortfall (6,817 - 2,085 = 4,732 tokens) at 200,000 tokens per 24 hours, 2.3 tokens a second: **the allowance refills steadily, about 8,300 tokens an hour, not all at once** (the earlier wording "a rolling 24 hours" was wrong in practice). One scenario completed, S03 under prompt version 2 on `gpt-oss-120b`: it still failed `unsupported_claims` and `cannot_confirm_said` (each of the five explanations says the cafe suits laptop use, which the data cannot say). Nothing else ran. The four experiments need about 190,000 tokens (the 13 pending `v2` scenarios about 65,000, `v2_low` about 32,000, `v2_k15` about 40,000, `v2_snip` about 56,000), which is a full day's allowance and about 23 hours of refill. Ways forward: wait and run them in pieces (the runner resumes), use a key from another Groq organization, or move the organization to Groq's Dev Tier (the limit message names it), which lifts the daily limit. This attempt also found a bug in the runner, fixed: when the limit stopped it before the first scenario finished, it crashed with a traceback instead of saying so.

*Open experiments, run 2026-12-19* (the allowance had refilled; one run each, so differences of one or two scenarios are within the run-to-run noise measured in Phase 5). Prompt version 2, effort `medium`, K = 25 on the shipped model (`v2`, 15 scenarios): every hard check passed 15 of 15, the explanation was about the wrong restaurant 0 times (version 1: 2 of 21), numbers matched 15 of 15, claims the data cannot support in 3 (S03, S10, S12; version 1: 6 of 21), one family fit not labelled inferred (S15, as in version 1), and a wish the data cannot confirm was said to be unconfirmable in 4 of 6 (version 1: 1 of 5). 91,936 tokens. So version 2 is a modest improvement, not a fix: laptop, anniversary and kids'-football claims remain.

On the 9 core scenarios, against `v2`:

| | `v2` (medium, K=25) | `low` effort | K = 15 | version 1 (`base`) |
|---|---|---|---|---|
| Hard checks | all pass | all pass | all pass | all pass |
| Unsupported claims (of 9) | 3 fail | 1 fails | 1 fails | 4 fail |
| Numbers match (of 9) | 9 | 8 | 8 | 8 |
| Tokens in / out per request | 3,793 / 2,974 | 3,745 / 911 | 2,861 / 2,707 | 3,637 / 2,588 |
| Seconds per request | 6.3 | 3.7 | 4.4 | 6.6 |
| Cost per request | $0.0034 | $0.0019 | $0.0029 | $0.0030 |
| Same places as `v2` | - | 84% | 73% | 84% |

*Effort `low`*: a third of the output tokens (911 against 2,974), 1.7 times faster, 44% cheaper, and no worse on the checks in this sample (fewer unsupported claims, one more number mismatch). At about 4,700 tokens a request it also fits the free tier's 8,000 a minute with room and gives about 43 uncached requests a day instead of about 30. This contradicts the Phase 3 impression that `low` follows the labelling rules less carefully; it needs a second run before the default changes. *K = 15*: 25% fewer input tokens, but only 73% of the places match and 56% of the first picks, one number mismatch, no clear gain. Keep 25. *Review snippets* (all 7 extras scenarios; 6 in common with `v2`): 6,212 tokens in against 3,896 (+59%), 33% dearer, same speed, unsupported claims in 4 of 7 (2 of 6 passed against 3 of 6 for `v2`), the "cannot confirm" wording still missing in S03 and S10, and one extras mention lost (S25). Same places as `v2` 80%, same first pick 67%. No sign that they help, so they stay off. The defaults are unchanged (`medium`, K = 25, snippets off). Candidate for the next change: `LLM_EFFORT=low`, after a repeat run (`python scripts/run_eval.py --name v2_low_r2 --effort low --scenarios core`).

The runs also hit two transient Groq rate-limit errors (a 413 for the per-minute limit on a 6,000-token request) that the app and the runner handled by retrying or falling back.

*Chosen settings and why.* Kept: `gpt-oss-120b` (the only model that passed every hard check), effort `medium` (not compared with `low` yet; the Phase 3 trial of `low` followed the labelling rules less carefully), `CANDIDATES_K` = 25 (not compared with 15), snippets off (not measured; they would add about 2,500 tokens a request, which on the free tier is more than one request fits in a minute).

**Done when**

- The evaluation runs with one command and saves its results. **Met.**
- Every scenario meets the two 100% targets. **Met for the 21 scenarios run with the shipped model and for every run of the other configurations; S25 to S27 only ran on `gpt-oss-20b` (they pass there).**
- The chosen settings are backed by the measurements, and the real cost and response time are written in place of the estimates in §12. **Cost and time: met. Settings: partly (the defaults are kept; four experiments are open).**

---

## Phase 6: Hardening and delivery

**Goal:** the project is easy to set up, demo and hand over.

**Tasks**

- [x] Go through the error-handling table in §7 and the Phase 6 cases in [edge-case.md](edge-case.md) (P6-01 to P6-08), and make sure each is handled and tested. Every row of §7 has a test in `tests/test_error_table.py` (two rows point to `test_app.py`); the P6 cases and how each was checked are in edge-case.md, section 7.
- [x] Fail fast with a clear message if `GROQ_API_KEY` is missing at startup. **Resolved as a setting, because the design says a missing key is not an error** (§7, P0-01): `REQUIRE_GROQ_API_KEY=true` makes the web app refuse to start without a key, with a clear message and no form. `scripts/check_setup.py` fails without a key unless `--no-ai`. By default the app still starts and now says so on its first page and in the server log.
- [x] Turn off Streamlit's error details for users: `client.showErrorDetails = "none"` in `.streamlit/config.toml`. Done in Phase 4. The value `false` is deprecated and means "show the stack trace", so the earlier wording of this task was wrong.
- [x] Check that no secrets or raw data are committed (`.env`, `data/raw/`). `scripts/check_release.py` (rules in `src/recommender/release_check.py`) and an optional pre-commit hook in `.githooks/`. It found one real gap, now closed: `.streamlit/secrets.toml` was not git-ignored.
- [x] `README.md` covering:
  - [x] What the project does, and its scope (Bangalore only, data snapshot)
  - [x] Setup: install, credentials, `build_dataset.py`, starting the app
  - [x] Configuration settings
  - [x] How to run the tests and the evaluation
  - [x] A summary of the evaluation results
- [x] Update Architecture.md with anything that changed during the build (§7, §8, §9, §10, §11, §13).
- [x] A demo script: 3–4 scenarios that show normal ranking, constraint relaxation, an extras-driven pick and the fallback. `docs/demo.md` (the talk track), `scripts/demo.py` (the same four from the terminal) and `src/recommender/demo.py` (the scenarios).
- [ ] Optional: deploy, for example to Streamlit Community Cloud, with `GROQ_API_KEY` stored as a deployment secret. **Not done.** The steps, and what the app needs for it (pinned `requirements.txt`, an import fallback so the app runs without the project installed, `REQUIRE_GROQ_API_KEY`), are in the README under "Deploying".

**Done 2026-12-13, except the optional deployment** (651 tests pass and 1 is skipped; none makes a network call).

*What was added.* Settings and app: `REQUIRE_GROQ_API_KEY`; clear start-up messages for a missing key, missing data and invalid settings (the page says what to do and shows no path or setting); a notice on the first page when there is no key; the app runs even if the project is not pip-installed (it adds `src/` to the path). Key hygiene: failure messages and the app's log handler scrub anything shaped like a Groq key. Checks: `scripts/check_setup.py` (Python, packages against the pins, settings, key, data and its budget limits, Git hygiene; `--live` makes one small real call), `scripts/check_release.py`. Dependencies: `requirements.txt` and `requirements-dev.txt` hold the exact versions the tests passed with (written by `scripts/freeze_requirements.py`, with platform markers kept); `pyproject.toml` ranges now start at the tested versions and stop before the next major one. Docs: README rewritten around a numbered quick start; `docs/demo.md`. 137 new tests (514 to 651).

*How it was checked beyond the unit tests.* A copy of exactly the files Git would commit (no `.env`, no data) was given a fresh virtual environment and set up by the README. `pip install -r requirements-dev.txt` installed 62 packages; `check_setup.py` listed the two expected problems with their fixes; the web app showed the "data has not been built" message and no form; `build_dataset.py` (with the CSV copied in, not downloaded again) produced a dataset with the same version hash as the original (`c3abbe21760d8e6f`), so the build is reproducible under the pins; `check_setup.py --no-ai` said Ready; a search in the web app, run headless, returned five cards with the fallback note; the app also ran after the project was uninstalled from that environment; a real server started from the copy answered `/_stcore/health` with `ok` and was stopped by its process id. The suite passed there (650 passed, 2 skipped). This found one bug, fixed: a portability test assumed a Git checkout and failed on a copy without `.git` (a ZIP download); it now skips.

*Not verified.* macOS and Linux, and Python 3.11 (only 3.12 on Windows is available here); a real `git clone` from a remote (the work was committed locally on 2026-12-13 and the release check, history included, passed on those commits); a deployment; demo steps 2 and 3 with the AI (only step 1 was run live, see the next paragraph); the pre-commit hook was run on this machine only inside temporary repositories, and it is not switched on in this repository (that is `git config core.hooksPath .githooks`). One optional test (escaped text against a real Markdown parser) stays skipped because `markdown-it-py` is not installed.

*Live check after the commit (new key, 2026-12-13).* `check_setup.py --live` passed (128 tokens in, 45 out). `scripts/demo.py --step normal` returned source `ai` in 6.5 s (3,032 tokens in, 2,919 out) with five picks, all candidates, every card fact from the data. Two of the five explanations name dishes the data does not give ("pasta", "pizza"): the known text-quality weakness, not caught by the checks. The new key had allowance for `gpt-oss-120b`, so the open Phase 5 experiments can be run now.

*Still open from Phase 5* (unchanged): four experiments and the prompt v2 verification; the commands are in the Phase 5 note.

**Done when**

- A new developer can go from cloning the repo to a running app by following only the README. **Met in a fresh copy and a fresh environment on one machine; not on a second machine or another OS.**
- All tests pass, and the evaluation results are in the README. **Met.**
- The demo runs end to end. **Met for the offline path, the simulated outage (`--step fallback`) and step 1 with the live AI, and by tests; steps 2 and 3 with the AI were not run live.**

---

## 3. Requirement traceability

| Problem statement requirement | Phase | Architecture section |
|---|---|---|
| Load and preprocess the Zomato dataset | 1 | §3, §5.1 |
| Extract name, location, cuisine, cost, rating | 1 | §5.1 |
| Collect location, budget, cuisine, minimum rating, extras | 4 (models in 2) | §5.2 |
| Filter restaurant data on user input | 2 | §5.3 |
| Pass structured results into an LLM prompt | 3 | §5.3 |
| Prompt that helps the LLM reason and rank | 3, tuned in 5 | §5.3, §5.4 |
| LLM ranks restaurants and explains each | 3 | §5.4 |
| Optional summary of choices | 3 | §5.4 |
| Display name, cuisine, rating, cost, explanation | 4 | §5.5 |

## 4. Risks to the plan

| Risk | Phase affected | Mitigation |
|---|---|---|
| Data turns out messier than expected | 1 | The Phase 1 data report shows this early. Allow the upper end of the estimate |
| Users expect cities other than Bangalore | 2, 4 | The scope is confirmed as Bangalore only. The UI says so, and other cities get a clear message. Adding a city later would need a second dataset, which is outside this plan |
| LLM responses are too slow for the UI | 3, 5 | Progress indicator, result cache, and measuring effort `low` in Phase 5 |
| LLM quality is not clearly better than the baseline | 5 | Prompt changes and review snippets. The baseline remains as the fallback either way |
| API spend during development | 3, 5 | Small with Groq: about $0.002 per request at $0.33 / $0.71 per million tokens. Fake responses in unit tests |
| Groq rate limits | 3, 5 | Groq's rate-limit table lists 30 requests and 8K tokens per minute for `openai/gpt-oss-120b` on the Developer plan. One request is about 4–5K tokens, so only one or two requests fit in a minute. Check the account's Limits page, pace evaluation runs, and fall back straight away on 429 |
| An open model ranks or explains less well than Claude would | 3, 5 | Strict structured outputs plus validation keep the output safe. The evaluation measures quality, and the baseline remains the fallback |
