# Demo script (about 10 minutes)

Four searches that show the product: a normal ranking, a search that has to be widened, a pick driven by an extra, and the app when the AI is unavailable. The same four run from the terminal with `python scripts/demo.py` (see the end).

## Before you start

1. `python scripts/check_setup.py` prints `Ready` (it checks the key, the settings, the packages and the data).
2. `streamlit run app/streamlit_app.py --server.address localhost` and open <http://localhost:8501>.
3. Know the limits of the free Groq tier: **about one uncached AI search a minute** and about 35 a day. Leave a minute between steps 1, 2 and 3, or talk through the results while you wait. A search you repeat is answered from the cache and costs nothing.
4. Nothing here needs a key to *work*. Without one, every step shows the rule-based ranking, which is also what step 4 shows. See "If the AI is not available" below.

## Step 1: a normal search

| Field | Value |
|---|---|
| Location | Koramangala 5th Block |
| Budget | Medium |
| Cuisines | Italian |
| Minimum rating | 4.0 |

Press **Find restaurants**. After about 7 seconds: five cards, "AI-ranked" beside the heading, a short summary and no notice.

Point out:
- The order is not just the rating. The AI is asked to trust a rating more when many people gave it: in the saved evaluation run it put Onesta (4.4 from 9,085 votes) ahead of Sixth Avenue Cafe (4.5 from 210 votes). The rule-based ranking, which weighs votes less, puts Sixth Avenue first. The exact order can differ from run to run.
- Each card: rating with votes, cost for two with its band, cuisines, and a reason that uses those numbers. Green chips are preferences the data confirms.
- Every fact on a card (name, rating, cost, cuisines) comes from the dataset, never from the AI. Only the wording of the reason and the summary is the AI's.

## Step 2: too strict, so the search is widened

| Field | Value |
|---|---|
| Location | Koramangala 5th Block |
| Budget | Low |
| Cuisines | Italian |
| Minimum rating | 4.5 |

Almost nothing is Italian, cheap and rated 4.5 or more there. Expect a warning, **"Some limits were relaxed to find enough matches"**: the minimum rating was lowered (to 3.9) and the budget widened to include medium.

Point out:
- The app tells you what it changed instead of quietly showing something else. Cuisine is never relaxed.
- Orange caveats on cards that miss an original limit ("₹600 for two, above your low budget"; "Rated 4.2, below your 4.5 minimum"). The caveats come from the data, not from the AI.

## Step 3: an extra decides the pick

| Field | Value |
|---|---|
| Location | Anywhere in Bangalore |
| Budget | Low |
| Cuisines | South Indian |
| Minimum rating | 4.0 |
| Extras | Quick service |
| Anything else? | a quick breakfast before work |

Expect quick-bite South Indian places (CTR, Brahmin's Coffee Bar and Taaza Thindi lead the rule-based list), each with a **grey** "quick service (inferred ...)" chip.

Point out:
- "Quick service" is not a column in the data. The app guesses it from the restaurant type and says it is a guess (grey chip, not green).
- The free-text wish is passed to the AI as data, never as instructions.

## Step 4: the AI is unavailable

The honest way to show this is to make it happen:

- **Without a key:** start a second copy of the app with no key, `GROQ_API_KEY= streamlit run app/streamlit_app.py --server.port 8502` (PowerShell: `$env:GROQ_API_KEY=" "; streamlit run app/streamlit_app.py --server.port 8502`). The first page already says "AI ranking is not set up on this server."
- **Rate limit:** with the key, search twice within a minute. The second, uncached search gets the free tier's per-minute limit and is answered by the rule-based ranking.
- **From the terminal:** `python scripts/demo.py --step fallback` simulates the service answering "rate limit" and needs no key.

Use Indiranagar, High, Continental, minimum rating 4.0, extra **Table booking**, text "anniversary dinner". Expect "Ranked by rating" beside the heading, the note "AI explanations are unavailable right now, so these are ranked by rating" with the reason ("The AI service is busy. Try again in a minute ..."), and five cards with fixed, factual reasons ("Rated 4.6 from 3,173 votes; ... ₹1,400 for two; table booking").

Point out:
- The user still gets five answers, never an error page or a stack trace.
- What is lost: the wish "anniversary dinner" is ignored (only the AI could weigh it), and the explanations are templates. What is kept: every filter, the table-booking extra and the order.
- Fallback results are not cached, so a short outage does not keep serving them.

## If the AI is not available during the demo

That is step 4 happening early. Say so, and carry on: the app keeps working with the rule-based ranking and a plain note. A daily allowance used up (about 200,000 tokens) behaves the same way, until it refills (about 8,300 tokens an hour, so roughly one search an hour). Check the key and network beforehand with `python scripts/check_setup.py --live` (one small call).

## What the AI does less well (say it before you are asked)

In the evaluation (see the README), every pick was a real candidate and met the limits, but the wording of the reasons sometimes goes beyond the data: "ambience", "vibe", "suitable for an anniversary". The checks catch a wrong restaurant's text and wrong numbers; they cannot catch every unsupported adjective.

## From the terminal

```powershell
python scripts/demo.py                  # AI for steps 1 to 3 when a key is set; waits between calls for the per-minute limit
python scripts/demo.py --offline        # never calls the AI: every step ranked by rating (free)
python scripts/demo.py --step relaxed   # one step: normal, relaxed, extras or fallback
python scripts/demo.py --pause          # wait for Enter between steps
```

The scenarios are defined in `src/recommender/demo.py`, and `tests/test_demo.py` checks that each one still shows what this page says against the real data.
