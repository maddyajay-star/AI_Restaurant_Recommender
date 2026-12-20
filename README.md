# Restaurant Recommender (Bangalore)

Tell it where you want to eat, your budget, the cuisines you like, a minimum rating, and any extras ("family-friendly", "quick service") or a wish in your own words. It returns five restaurants, each with a reason. The candidates come from filtering the [Zomato dataset](https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation) (12,459 Bangalore restaurants). An LLM (`openai/gpt-oss-120b` on [Groq](https://groq.com)) ranks the best 25 and explains the top 5. Every fact on a result card comes from the data, every AI answer is checked against it, and if the AI is unavailable the app falls back to a rule-based ranking instead of failing.

**Scope**

- **Bangalore only.** Other cities get a clear "Only Bangalore is covered" message. "Location" means a Bangalore locality or area.
- **A snapshot, not live data.** Ratings, prices and open/closed status are from one download of the dataset (revision `5738e9ed…`) and may be out of date.
- **Soft preferences are guesses.** The data has no column for ambience, parking or "good for kids". "Family-friendly" and "quick service" are guessed from the restaurant type, and the app labels them as inferred.

The design documents are in [docs/](docs/): [ProblemStatement](docs/ProblemStatement.md), [Architecture](docs/Architecture.md), [implementation plan](docs/implementation-plan.md) and [edge cases](docs/edge-case.md). You do not need them to run the app; this README is enough.

## Status

All six phases of the implementation plan are done: setup, data ingestion, filtering and the rule-based baseline, LLM integration, the web interface, evaluation, and hardening and delivery. Known gaps:

- Each of Phase 5's tuning experiments was run once, so small differences are noise (see [Evaluation results](#evaluation-results)). The shipped defaults are unchanged.
- Prompt version 2 was checked on 15 scenarios with the shipped model: modestly better wording, not a fix.
- Developed and tested on **Windows with Python 3.12 only**. macOS, Linux and Python 3.11 are expected to work (the code builds paths with `pathlib`, reads and writes UTF-8 explicitly, and Git fixes line endings; tests check this) but have not been tried.
- A web page and API for Vercel are built and tested locally ([Web page and API](#web-page-and-api-vercel)), but **nothing is deployed**: the dataset still has to be committed on purpose (licence check), and the Vercel project set up. The Streamlit deployment is documented in [Deploying](#deploying-optional).

## Quick start

Needs Python 3.11 or later and Git (a ZIP download of the code works too). A new clone has no data and no key; the steps below add both.

1. **Get the code and a virtual environment.**

   ```powershell
   git clone <this repository> restaurant-recommender
   cd restaurant-recommender
   python -m venv .venv                 # macOS/Linux: python3 -m venv .venv
   .venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
   ```

2. **Install the tested versions** (the exact versions the tests passed with, plus this project and the test tools):

   ```powershell
   pip install -r requirements-dev.txt
   ```

3. **Add your Groq key** (optional: without it the app works with the rule-based ranking). Get a key from the [Groq console](https://console.groq.com/keys), copy `.env.example` to `.env` (`Copy-Item .env.example .env`, or `cp .env.example .env`) and set `GROQ_API_KEY=` in it. `.env` is git-ignored.

4. **Build the dataset** (downloads 574 MB once, then about 10 seconds):

   ```powershell
   python scripts/build_dataset.py
   ```

5. **Check that everything is in place.** It reports every problem with how to fix it (add `--no-ai` if you chose to skip the key):

   ```powershell
   python scripts/check_setup.py
   ```

6. **Start the app:**

   ```powershell
   streamlit run app/streamlit_app.py
   ```

   It opens at <http://localhost:8501>. On a fresh clone, before step 4, the page says the data has not been built and which command to run.

   By default Streamlit listens on every network interface, so other machines on your network can reach the app (and use your Groq quota). To keep it to your own computer, add `--server.address localhost`.

`pip install -e ".[dev]"` also works and installs the newest versions the ranges in `pyproject.toml` allow, which may be newer than the tested ones.

### Credentials

The key is read from `.env` or the environment (a real environment variable wins over `.env`). It is never printed or logged: `Settings` hides it, failure messages and the app's server log have anything shaped like a Groq key removed, and `scripts/check_release.py` looks for it in everything Git would commit. An empty `GROQ_API_KEY` counts as not set.

**If the key is missing:**

| Where | By default | With `REQUIRE_GROQ_API_KEY=true` |
|---|---|---|
| Web app | Starts. The first page says "AI ranking is not set up on this server", the server log says so once, and every search is answered by the rule-based ranking with a note | Refuses to start: shows "not ready: this deployment requires an AI key" and no form. The log names the setting |
| `scripts/check_setup.py` | Fails with how to fix it (a warning with `--no-ai`) | Fails |
| Command line and demo | Work, and say why there is no AI | Same: the setting only guards the web app and the setup check |
| Evaluation (`run_eval.py`) | Stops with a setup message; use `--no-ai` for the rule-based run | Same |

Set `REQUIRE_GROQ_API_KEY=true` on a deployment, so a forgotten secret is noticed at start-up instead of being served silently as rule-based results.

To check the key itself (one small Groq call, a fraction of a cent):

```powershell
python scripts/check_setup.py --live      # or: python scripts/smoke_test_llm.py
```

## Building the dataset

```powershell
python scripts/build_dataset.py
```

This downloads `zomato.csv` (574 MB) from Hugging Face to `data/raw/` at the pinned revision, then writes:

- `data/processed/restaurants.parquet`: one row per restaurant, cleaned and de-duplicated
- `data/processed/data_report.json`: row counts, null rates, localities, rating and cost distributions, checks of the dataset assumptions, and the dataset version

The download is skipped if `data/raw/zomato.csv` already exists. Use `--force` to download it again. An interrupted download resumes when you re-run the script. The build itself takes about 10 seconds. With `--review-snippets` (or `INCLUDE_REVIEW_SNIPPETS=true`) it also extracts two review excerpts per restaurant, which takes about 2 minutes. Run `python scripts/build_dataset.py --help` for all options.

Re-running on the same input produces byte-identical files. `dataset_version` in the report is a hash of the Parquet file, so it changes whenever the cleaned data changes.

**Backup.** The app needs only `data/processed/restaurants.parquet`. If the dataset ever disappears from Hugging Face, keep a copy of `data/raw/zomato.csv` (or the processed file) outside the repo, and copy it back into `data/raw/` to rebuild. Both folders are git-ignored.

### What the data report found

Results of the build at the pinned revision (2026-12-13):

| Check | Result |
|---|---|
| Rows | 51,717 loaded, none malformed. 39,258 duplicate listings removed, leaving **12,459 restaurants** |
| Bangalore only | Confirmed. No locality or area names another city. 96% of addresses say Bangalore; the rest are Bangalore street addresses without the city name |
| Localities and areas | 93 `location` values and 30 `listed_in(city)` areas. 9 restaurants have no location |
| Ratings are text | Confirmed. 65 distinct raw values. 9,457 restaurants rated (1.8–4.9, median 3.7); 3,002 (24%) not yet rated (`NEW`, `-` or blank). No unparseable values |
| Costs have commas | Confirmed. 6,917 raw rows, e.g. `"1,200"`. 66 restaurants have no cost. Range ₹40–₹6,000 |
| Encoding damage | Confirmed. 65 distinct names and 11 addresses repaired (e.g. `CafÃƒÂ©` → `Café`) |

### Budget bands

Set from the cost distribution of the 12,393 restaurants with a cost (₹ for two): median ₹400, 33rd percentile ₹300, 67th ₹500, 90th ₹850.

| Band | Range | Share |
|---|---|---|
| low | up to ₹300 | 41% |
| medium | ₹301–700 | 43% |
| high | over ₹700 | 15% |

Why these limits: they follow restaurant types. The median Quick Bites costs ₹300, so typical quick bites are "low". The median Casual Dining costs ₹700, so a typical sit-down meal is "medium". Bars, pubs, lounges and fine dining (medians ₹1,200 and up) are "high". The earlier guesses (400 and 800) put 59% of restaurants in "low", which made it too broad to be useful. A 300/600 split is more even but would push half of all casual-dining places into "high". The limits can be changed with `BUDGET_LOW_MAX` and `BUDGET_MEDIUM_MAX`; rebuild the dataset afterwards, because `budget_band` is stored in the Parquet file.

## Running the web app

After building the dataset:

```powershell
streamlit run app/streamlit_app.py
```

It opens at <http://localhost:8501>. Pick a location, budget, cuisines and a minimum rating, add any extras or a wish in free text, and press **Find restaurants**. Nothing is searched until you press the button. You get the AI summary and one card per pick: name, locality, rating with votes, cost for two, cuisines, a short explanation, green chips for the preferences it matches (grey for ones only guessed from the restaurant type) and orange chips for caveats. A banner lists any relaxed constraint, a note says when the answer is the rule-based fallback, and an empty search offers one-click suggestions.

- **Without `GROQ_API_KEY`** the app uses the rule-based ranking and says so on the first page and in the results (and stops at start-up if `REQUIRE_GROQ_API_KEY=true`; see [Credentials](#credentials)). With a key, an uncached request takes about 7 seconds, and the free tier allows about one per minute (see [Rate limits](#rate-limits)). Repeating a search inside the cache lifetime is instant.
- **The look** comes from `.streamlit/config.toml` (colours, Inter and Fraunces fonts, corner radius) and `app/styles.css` (cards and layout). The fonts are loaded by the visitor's browser from Google Fonts, the only outside request the page makes. If they cannot load, the browser's own fonts are used.
- **Text from the model or the dataset is never treated as HTML or Markdown.** It is escaped before it is shown, and a URL or e-mail address in it is not turned into a link. The only HTML is two fixed blocks (the style sheet and the progress view), and a test checks this.
- **Errors** show a friendly message. Details go to the server log only, and `client.showErrorDetails = "none"` keeps Streamlit's own error pages from showing a stack trace.
- On a narrow screen the form comes first, and the progress view and results appear directly below it.

## Web page and API (Vercel)

A second interface for hosts that cannot run Streamlit: a static page in `public/` and a small JSON API (`api/index.py`, built in `src/recommender/web.py`) that calls the same `recommend()`. The steps and decisions are in [docs/deployment-plan.md](docs/deployment-plan.md).

```powershell
python scripts/dev_server.py        # the page and the API together at http://localhost:8000, no Node needed
```

| Route | Does |
|---|---|
| `GET /api/health` | Up or not, the dataset version, whether AI is set up (never the key) |
| `GET /api/options` | The locations, budgets, cuisines and extras the form offers, from the data |
| `POST /api/recommend` | A search in, the page's data out: picks, the AI or rating label, notices |

- **An AI allowance per visitor.** The Groq allowance is shared by everyone, so each visitor gets `WEB_AI_PER_HOUR` AI searches an hour (default 5). After that the page still answers, ranked by rating, and says so. `WEB_AI_ENABLED=false` turns the AI off for the whole site. Vercel instances share no memory, so the count is per instance unless you set `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` (not yet tried against a real Upstash database).
- **Nothing from the server becomes HTML.** The page builds everything with `textContent`, a test fails if the script gains `innerHTML` or similar, and `vercel.json` sends a content security policy that only allows this site's own files.
- **Failures are plain.** A missing dataset or setting is a 503 "not ready" with no path or setting in it, a bad choice is a 422 that names the allowed values without repeating the input, and anything unexpected is a generic 500.
- **Installing.** Vercel installs only `requirements.txt`: the API without Streamlit, about 188 MB measured on Windows against Vercel's 250 MB limit (confirm on the first build). For the Streamlit app add `requirements-streamlit.txt`; `requirements-dev.txt` installs everything.
- **Before the first deploy.** `data/processed/` is git-ignored, so a Vercel build from Git has no data and `/api/health` answers 503. Once you have checked that you may publish the dataset: `git add -f data/processed/restaurants.parquet data/processed/data_report.json`. Set `GROQ_API_KEY` (a separate key from your local one) and `REQUIRE_GROQ_API_KEY=true` in the Vercel dashboard, and keep Deployment Protection on until you have tried the limit.

## Getting recommendations (command line)

After building the dataset:

```powershell
python scripts/recommend_cli.py --location Koramangala --budget medium --cuisine Italian --min-rating 4.0
python scripts/recommend_cli.py --location "Anywhere in Bangalore" --budget low --extra quick_service
python scripts/recommend_cli.py --location HSR --budget high --cuisine "North Indian,Chinese" --include-unrated --json
python scripts/recommend_cli.py --location Indiranagar --budget medium --extra family_friendly --free-text "a quiet place for a birthday dinner" --verbose
python scripts/recommend_cli.py --location Indiranagar --budget medium --no-ai
```

| Option | Values |
|---|---|
| `--location` | A Bangalore locality or area (case and spacing don't matter), or "Anywhere in Bangalore". Unknown names get suggestions |
| `--budget` | `low` (up to ₹300 for two), `medium` (₹301–700), `high` (over ₹700) |
| `--cuisine` | Repeat, or separate with commas. Exact cuisine names from the data, any case |
| `--min-rating` | 0.0–5.0, default 3.5 |
| `--include-unrated` | Also show new places that have no rating yet. They are listed after rated ones |
| `--extra` | `family_friendly`, `quick_service`, `delivery`, `table_booking`; repeat for several |
| `--free-text` | Other wishes for the AI, e.g. "outdoor seating" or "a quiet place for a birthday dinner". Sent to the model as data, never as instructions. Ignored with `--no-ai` |
| `--no-ai` | Skip the LLM and use the rule-based ranking |
| `--verbose` | Show log lines and the token usage of the call, and why the AI was skipped, if it was |
| `--json` | Print the full response |

If fewer than 8 restaurants match, the search is relaxed in a fixed order: the minimum rating is lowered by 0.3 (at most twice), then the budget is widened to the next band, then the search is widened from the locality to its nearby areas. Steps that turn out not to be needed are undone. The relaxations are listed above the results, and each restaurant that misses one of your original limits shows a ⚠ caveat. Cuisine is never relaxed.

Exit codes: 0 results shown, 1 dataset missing or out of date, 2 invalid input, 3 no results (city not covered, unknown location or cuisine, or no matches).

### How the AI ranking works

1. The filters and relaxation above choose up to 25 candidates, pre-ranked by a vote-weighted rating.
2. The model gets the preferences and the candidates as labelled JSON blocks. It picks and orders the best 5 and writes a short explanation for each. Fits that the data can only suggest (for example, "family dining" guessed from the restaurant type) must be marked as inferred.
3. The answer is checked: only IDs of the candidates are accepted, duplicates and extra branches of one chain are dropped, long text is cut, and every fact on the card (name, rating, cost, cuisines, caveats) comes from the dataset, never from the model. If a pick was dropped, the AI summary is replaced with a template summary, because it might mention a hidden restaurant.
4. Any failure (no key, timeout, rate limit, server error, a cut-off or invalid answer, too few valid picks) gives the rule-based ranking instead, with `source = "fallback"` and a `fallback_reason`. A request with valid preferences always gets an answer. A real call takes about 7 seconds; the worst case, with every retry used, is about 3 minutes, because each call has a hard deadline.

Successful AI results are cached in memory (256 entries, least recently used), keyed on the normalized preferences plus the dataset version, prompt version, model and reasoning effort. Fallback results are never cached, so one brief outage doesn't keep serving fallback results.

### Rate limits

Groq's free tier allows **8,000 tokens per minute** for this model. One request uses about 3,700 tokens in and 2,500 out (80% of the output is the model's reasoning at `LLM_EFFORT=medium`), 5,000–7,500 in all, so about **one uncached AI request per minute** fits. A second request inside that minute gets a 429 and is answered with the rule-based fallback straight away, without waiting. Options: upgrade the Groq plan (removes the limit), set `LLM_EFFORT=low` (about a third of the output tokens and 2.5 times faster, but the model follows the labelling rules less carefully), or lower `CANDIDATES_K`. Results that are already cached cost nothing.

There is also a **daily limit of 200,000 tokens for the whole Groq organization**: every key, the web app, the evaluation and the demo share it. A full allowance is about 33 to 38 uncached requests. Measured in Phase 5: $0.0026 and 5.7 s a request on average. The allowance refills steadily, not all at once: 200,000 tokens a day is about 2.3 tokens a second, so after it is spent roughly 8,300 tokens (about one search) come back every hour. Groq's error message says how long a request must wait (for example "try again in 34m"). Until then every search gets the rule-based ranking. Running the evaluation uses the same allowance, so a new key from the same organization does not help; Groq's Dev Tier removes the limit.

### Check Phase 3 against the real API

```powershell
python scripts/check_scenarios.py --fallbacks   # free: timeout, stalled response, 429, 500, 401, bad JSON, no key, no connection
python scripts/check_scenarios.py --live        # five real scenarios, about 6 minutes (spaced for the rate limit)
```

The failure checks run the real Groq SDK against a small local server, with a dummy key. The live run makes five real Groq calls.

## Demo

[docs/demo.md](docs/demo.md) is a ten-minute script with four searches: a normal ranking, a search that has to be widened, a pick driven by an extra, and the app when the AI is unavailable. The same four run from the terminal:

```powershell
python scripts/demo.py --offline     # free, no key: every step ranked by rating
python scripts/demo.py               # steps 1 to 3 use the AI when a key is set (waits between calls for the rate limit)
python scripts/demo.py --step fallback --pause
```

The fourth step simulates an AI outage, so it never depends on quota. If the credit or the daily allowance runs out in the middle of a demo, the app keeps working with the rule-based ranking and says so; that is the fourth step.

## Configuration

All settings are environment variables (or entries in `.env`; [.env.example](.env.example) lists them with their defaults). An invalid value stops the app with a message listing every problem; it never falls back to a default silently.

| Setting | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | none | Groq API key. Empty counts as not set; without it the app uses the rule-based ranking |
| `REQUIRE_GROQ_API_KEY` | `false` | `true`: the web app and `check_setup.py` refuse to run without a key |
| `WEB_AI_ENABLED` | `true` | Web API only. `false`: every search is answered from the data, with no AI call |
| `WEB_AI_PER_HOUR` | `5` | Web API only. AI searches one visitor gets an hour; `0` means none |
| `UPSTASH_REDIS_REST_URL`, `UPSTASH_REDIS_REST_TOKEN` | none | Web API only. Both set: the per-visitor count is shared by every Vercel instance |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq model |
| `LLM_EFFORT` | `medium` | `reasoning_effort`: `low`, `medium` or `high` |
| `LLM_TIMEOUT_SECONDS` | `60` | Timeout of each Groq call (the whole call has a hard deadline a little later) |
| `LLM_MAX_RETRIES` | `1` | Retries of a timed-out, dropped or 5xx call (never a 429) |
| `LLM_MAX_COMPLETION_TOKENS` | `8000` | Output limit per call, reasoning included |
| `CANDIDATES_K` | `25` | Candidates sent to the model |
| `RESULTS_N` | `5` | Picks shown |
| `BUDGET_LOW_MAX`, `BUDGET_MEDIUM_MAX` | `300`, `700` | Budget band limits (₹ for two). Stored in the dataset: rebuild after changing them |
| `RATING_PRIOR_VOTES` | `50` | Weight of the vote count in the pre-ranking |
| `INCLUDE_REVIEW_SNIPPETS` | `false` | Add review excerpts to the prompt (rebuild with `--review-snippets`; adds about 2,500 tokens a request) |
| `CACHE_MAX_ENTRIES` | `256` | Size of the in-memory result cache |
| `LOG_FREE_TEXT` | `false` | Log the visitor's free text. Leave off on a deployment: people may type personal details |
| `HF_DATASET_REVISION` | pinned commit | Dataset revision to download |

## Running the tests

```powershell
pytest                       # about 650 tests, under a minute, no network and no key needed
pytest tests/test_app.py     # one file
```

The suite never calls Groq or Hugging Face (a fixture fails any test that tries). Tests that need the real dataset are skipped until you run `scripts/build_dataset.py`; one more (escaped text against a real Markdown parser) is skipped unless `markdown-it-py` is installed. What the files cover:

| File | What it checks |
|---|---|
| `test_cleaning`, `test_filtering` | Data cleaning, filters, relaxation, pre-ranking and the rule-based fallback |
| `test_prompting`, `test_llm_validation`, `test_ai_service` | The prompt, Groq errors and retries, validating and merging the answer, the cache, logs |
| `test_error_table` | Every row of the error-handling table (Architecture section 7), end to end |
| `test_app`, `test_presentation` | The web app run headless, including escaping, errors and start-up failures |
| `test_evaluation` | The evaluation checks and runner |
| `test_config`, `test_setup_check`, `test_release_check`, `test_requirements`, `test_portability`, `test_demo` | Settings, the start-up and release checks, pinned versions, OS independence, the demo scenarios |

Visual checks (layout, fonts, a narrow screen) are done by hand.

## Evaluating the recommendations

`tests/eval/scenarios.json` holds 27 preference scenarios (common requests, strict ones that need relaxing, extras, free text the tags don't cover, unrated places, a city that isn't covered, fewer than five results, prompt injection, conflicting wishes and wishes the data can't confirm). `scripts/run_eval.py` runs them and checks every answer automatically. See [tests/eval/README.md](tests/eval/README.md) for the checks.

```powershell
python scripts/run_eval.py --name rules --no-ai                 # the rule-based ranking: free, no key needed
python scripts/run_eval.py --name base                          # all scenarios against Groq (about 150,000 tokens)
python scripts/run_eval.py --name low --effort low --scenarios core
python scripts/run_eval.py --report base                        # print a saved run
python scripts/run_eval.py --compare base low                   # runs side by side
python scripts/run_eval.py --side-by-side base rules S01,S06    # AI picks next to the rule-based picks
```

Results are saved to `tests/eval/results/<name>.json` after every scenario, with the model, effort, K, prompt version and dataset version. Running the same command again carries on where it stopped. The run prints its total tokens and estimated cost.

**A live run uses the Groq key's quota**, the same quota the web app uses. The free tier allows 8,000 tokens a minute and about 200,000 a day for each model; the full set takes most of a day's allowance, so the app answers with the rule-based ranking until the allowance frees up. The runner paces itself, waits out the per-minute limit and stops cleanly at the daily one.

### Evaluation results

Measured on 2026-12-13 with `gpt-oss-120b`, effort `medium`, 25 candidates, prompt version 1 (the `base` run: 24 of the 27 scenarios, 21 of them with an AI call). The saved runs are in `tests/eval/results/`.

| Check | Result |
|---|---|
| Every pick is a real candidate (target 100%) | **21 of 21** |
| Every pick meets the user's limits, or the relaxation is reported and the pick has a caveat (target 100%) | **21 of 21** |
| Other hard checks: pick count (never padded), card facts equal the data, no ids in the text, early exits make no AI call | all met. The rule-based baseline also passes every hard check (24 of 24) |
| Cost and speed per AI request | 3,044 tokens in, 2,274 out; 5.7 s (2.4–8.1 s); **$0.0026**. About 33–38 uncached requests fit in the free daily allowance |
| Text quality | The weak part. Claims the data cannot support ("ambience", "vibe", "suitable for an anniversary") in 6 of 21 scenarios; once the text under a card described another restaurant, once a summary named a restaurant that was not shown |

What the evaluation changed: the validator now replaces an explanation about another restaurant and a summary that names a hidden one with the template text; the number check no longer misreads "4.2 ratings" or "₹301–700"; a per-minute "request too large" is treated as a rate limit; the prompt was reworded (version 2).

By hand against the rule-based baseline (10 scenarios, [tests/eval/ai_vs_baseline.md](tests/eval/ai_vs_baseline.md)): the AI was better on 4 (it weighs a rating against its votes, stays in the area and budget, explains relaxations), the same on 4, mixed on 1, worse on 1. It loses on wording, not on the choice of restaurants.

`gpt-oss-120b` against `gpt-oss-20b` (9 core scenarios): 20b is faster (3.7 s against 6.6 s) and cheaper, but explained the wrong restaurant in 3 of 9 (120b: 1 of 9) and sometimes returned fewer than 5 picks. **120b is the default.**

**Experiments run 2026-12-19** (one run each, 9 core scenarios unless noted; against prompt version 2 at effort `medium`, K = 25):

| | effort `low` | K = 15 |
|---|---|---|
| Hard checks | all pass | all pass |
| Output tokens per request | 911 against 2,974 | 2,707 |
| Seconds, cost per request | 3.7 s, $0.0019 against 6.3 s, $0.0034 | 4.4 s, $0.0029 |
| Unsupported claims (of 9) | 1 against 3 | 1 |
| Same places as the reference | 84% | 73% |

Prompt version 2 on 15 scenarios: every hard check passed; the explanation was never about the wrong restaurant (version 1: 2 of 21); unsupported claims in 3 (version 1: 6 of 21). Effort `low` was no worse on these checks, 1.7 times faster and 44% cheaper, and would give about 43 uncached requests a day instead of about 30; it needs a repeat run before it becomes the default. K = 15 showed no clear gain. Review snippets (all 7 extras scenarios) cost 59% more input tokens, did not reduce unsupported claims (4 of 7 still failed) and lost one extras mention. **Defaults unchanged.**

## Deploying (optional)

Not carried out; these are the steps the design calls for. The example is [Streamlit Community Cloud](https://streamlit.io/cloud), which runs `app/streamlit_app.py` straight from a GitHub repository.

1. **Data.** The 574 MB raw CSV must never go into Git, and the host cannot be expected to download and build it. The processed `data/processed/restaurants.parquet` is about 1 MB. On a deployment branch, add it explicitly (`.gitignore` excludes it by default):

   ```powershell
   git add -f data/processed/restaurants.parquet data/processed/data_report.json
   ```

   The dataset card declares no licence, and the data is derived from Zomato listings: check that you may redistribute it before pushing it to a public repository.
2. **Packages.** `requirements.txt` at the root lists the pinned runtime versions; the app also runs from a checkout where the project itself is not installed.
3. **Secrets.** Put `GROQ_API_KEY` and `REQUIRE_GROQ_API_KEY = "true"` in the host's secrets settings, never in the repository. Streamlit documents that top-level secrets are also set as environment variables, which is where the app reads them (confirm this for your host). Leave `LOG_FREE_TEXT` off. `.streamlit/secrets.toml`, the local equivalent, is git-ignored.
4. **Before you push:** `python scripts/check_release.py`. Then set the main file to `app/streamlit_app.py`, pick Python 3.12, and open the deployed app once to check that the first page loads with no "not ready" message.
5. **Limits.** The free Groq tier allows about one uncached AI search a minute and about 35 a day, shared by every visitor. Past that, visitors get the rule-based ranking with a note, not an error. Stack traces are switched off (`client.showErrorDetails = "none"`).

## Before you publish or share the repository

```powershell
python scripts/check_release.py                  # everything Git would commit, and the whole history
git config core.hooksPath .githooks              # optional: run the check before every commit
chmod +x .githooks/pre-commit                    # macOS/Linux only
```

The check refuses `.env`, `.streamlit/secrets.toml`, private keys and anything under `data/raw/`; files over 10 MB; text shaped like a Groq, Hugging Face, GitHub, OpenAI/Anthropic or AWS key; the exact key from your own `.env`; and a `.gitignore` that no longer covers `.env`, `.streamlit/secrets.toml` and `data/raw/zomato.csv`. It reads the commit history too: **if a key was ever committed, revoke it in the Groq console and issue a new one.** Removing it from the latest commit does not remove it from history. A deliberate dummy value can carry `release-check: allow` on its line. It prints the file and line, never the secret.

## Project layout

```
data/raw/          zomato.csv (git-ignored)
data/processed/    cleaned dataset (git-ignored)
docs/              demo.md (the demo script) and the design documents
scripts/           build_dataset.py (ingestion), check_setup.py (is this machine ready?),
                   recommend_cli.py, demo.py, smoke_test_llm.py,
                   check_scenarios.py (Phase 3 acceptance check, makes real Groq calls),
                   run_eval.py (Phase 5: run the evaluation scenarios, compare runs),
                   check_release.py (no secrets or raw data in Git), freeze_requirements.py (regenerate the pins),
                   dev_server.py (the page and the API together, locally)
src/recommender/   application code:
                     config.py, models.py, service.py (recommend)
                     data.py (cleaning rules, dataset loading), ingest.py (build pipeline)
                     filtering.py (filters, relaxation, pre-ranking), fallback.py (template ranking)
                     prompting.py (system prompt, user message), llm.py (Groq call, errors, retries)
                     validation.py (validate and merge the answer), cache.py (result cache)
                     presentation.py (labels and safe text for the UI; no Streamlit code)
                     web.py (the FastAPI app), webview.py (what the page shows), limits.py (AI allowance per visitor)
                     evaluation.py (scenarios, automatic checks, resumable runner, cost, comparison)
                     setup_check.py (start-up checks), release_check.py (secret and raw-data check), demo.py (demo scenarios)
app/               streamlit_app.py (the web app), styles.css (cards and layout)
.streamlit/        config.toml (theme, error details off)
.githooks/         pre-commit (optional hook that runs check_release.py)
tests/             unit tests (test_app.py runs the app headless); tests/eval/ holds the evaluation scenarios and saved runs
requirements.txt (the API), requirements-streamlit.txt, requirements-dev.txt   exact versions the tests passed with (pyproject.toml has the allowed ranges)
api/               index.py (Vercel entrypoint)
public/            index.html, app.js, styles.css (the static page)
vercel.json, .vercelignore, .python-version   Vercel settings
```

## Decisions

| Decision | Value | Date |
|---|---|---|
| Scope | Bangalore only. "Location" means a Bangalore locality or area | 2026-12-13 |
| Stack | Python 3.11+ and Streamlit | 2026-12-13 |
| LLM | `openai/gpt-oss-120b` on Groq, through the `groq` Python SDK. Claude was the first choice; Groq replaced it in Phase 3 | 2026-12-13 |
| Development API budget | Not set. At Groq's prices a full evaluation run costs roughly $0.10, so the rate limits matter more than the cost (see [Rate limits](#rate-limits)) | |
| Dataset revision | Hugging Face commit `5738e9eda2fad49ad51c6e0ed26e761d9b947133` | 2026-12-13 |
| Budget bands (₹ for two) | low ≤ 300, medium 301–700, high > 700 (see [Budget bands](#budget-bands)) | 2026-12-13 |
