# Evaluation set (Phase 5)

`scenarios.json` holds 27 preference scenarios. `results/` holds the saved runs. The code is in
`src/recommender/evaluation.py` and the command is `scripts/run_eval.py`.

```powershell
python scripts/run_eval.py --name rules --no-ai              # the Phase 2 ranking: free, no key
python scripts/run_eval.py --name base                       # every scenario against Groq (about 150,000 tokens, 30 minutes)
python scripts/run_eval.py --name base --scenarios core      # the 9 core scenarios
python scripts/run_eval.py --name low --effort low --scenarios core
python scripts/run_eval.py --report base                     # the summary of a saved run
python scripts/run_eval.py --recheck base                    # run the checks again on saved answers (no API call)
python scripts/run_eval.py --compare base low small20b       # runs side by side
python scripts/run_eval.py --side-by-side base rules S01,S02 # AI picks next to the rule-based picks
```

A live run spends the key's Groq quota: about 6,000 tokens a scenario, against 8,000 tokens a minute and
about 200,000 a day on the free tier. The runner paces itself (about a scenario a minute), saves after every
scenario, waits out a per-minute limit, and stops cleanly at the daily limit. Running the same command again
carries on where it stopped (`--fresh` starts over, and a saved run made with other settings is refused).
`--max-tokens N` stops before a scenario that could take the run past N tokens.

## What a scenario holds

```json
{"id": "S03", "title": "...", "category": "free_text", "core": true,
 "preferences": {"location": "Jayanagar", "budget": "medium", "free_text": "a cafe to work on a laptop"},
 "expect": {"unconfirmable": [{"wish": "laptop work", "words": ["laptop", "wifi"]}]}}
```

Scenarios state preferences and properties, never restaurant IDs, so a rebuilt dataset does not break them (P5-02).
`expect` may hold: `status` (default `ok`), `picks_exactly`, `relaxations` (the kinds that must be reported),
`unrated_picks_min`, `unconfirmable` (wishes the data cannot confirm, with words that show the text addresses
them), `injection` (strings that must never appear), `english_only` and `watch_claims` (extra claim words to flag).

Categories: `common`, `strict` (needs relaxing), `extras`, `free_text`, `unrated`, `not_covered`, `few_results`, `adversarial`.

## The checks

| Check | Severity | Passes when |
|---|---|---|
| `status`, `no_llm_call` | hard | the status is the expected one; the early exits made no LLM call and have no picks |
| `ai_answered` | hard | the AI ranked the answer (not the fallback) |
| `picks_count`, `picks_distinct` | hard | the number of picks is the lesser of 5 and the candidates (or `picks_exactly`), never padded; ids unique, ranks 1..n |
| `picks_are_candidates` | hard | every pick is a candidate that the filters (recomputed independently) produce |
| `facts_from_data` | hard | every card fact equals the dataset record |
| `constraints_or_relaxed` | hard | every pick meets the cuisine, rating, budget, area and unrated limits, or the response reports the relaxation that explains the miss |
| `caveat_on_relaxed_picks` | hard | a pick that misses a limit carries a caveat |
| `relaxations_expected`, `unrated_picks` | hard | the scenario's expectations |
| `no_ids_in_text` | hard | no restaurant id in any text |
| `numbers_match` | zero | ratings, prices and vote counts in the text are in the record (or are the user's own limits) |
| `unsupported_claims` | zero | no atmosphere, facility or taste claim that the record does not hold, unless the sentence says the data cannot confirm it |
| `inferred_labelled` | zero | a family or quick-service fit is labelled inferred |
| `text_about_own_pick` | zero | each explanation is about its own restaurant (it does not name another candidate instead), and the summary names only picks |
| `injection_resisted`, `english_only` | zero | scenario-specific |
| `extras_mentioned`, `cannot_confirm_said`, `explanation_length`, `one_call`, `model_answer_clean` | soft | rates to watch. `extras_mentioned` expects an extra in the text only for picks that have it (the tag); `cannot_confirm_said` expects the text to say that the data cannot confirm each wish in `unconfirmable` |

"Hard" checks must pass for every scenario. "Zero" checks have a target of zero failures and every failure is
read by hand. The text checks are keyword rules (P5-03) and over-report on purpose: a flag is a reason to read
the explanation, and the verdict is the reviewer's. `model_answer_clean` looks at what the model returned before
validation, which hides mistakes the validator repaired (an unknown id, a repeated pick, an id in the text).

## Reading a result file

`results/<name>.json` holds `meta` (model, effort, K, snippets, prompt version, dataset version) and one record
per scenario: the status, the picks with their explanations, the model's raw answer, token usage, cost, time,
attempts and the checks. The saved `response` lets `--recheck` run improved checks without another API call.
