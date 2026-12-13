# The AI ranking against the Phase 2 baseline, by hand (10 scenarios)

Written by Claude from the saved runs `base` (gpt-oss-120b, effort medium, K=25, prompt version 1) and `rules`
(the Phase 2 rule-based ranking), after reading both lists and every explanation. These are one reader's judgements
on the data in the files, not a user study, and each "better" or "worse" can be argued. To see the tables again:

```powershell
python scripts/run_eval.py --side-by-side base rules S01,S02,S04,S06,S07,S10,S11,S12,S16,S17
```

The baseline ranks by rating weighted by votes. The AI sees the same 25 candidates (K=25) and picks 5.

| Scenario | Same 5 places? | What the AI did differently | Verdict |
|---|---|---|---|
| S01 Koramangala, medium, Italian, 4.0+ | 4 of 5 | Put Onesta (4.4 from 9,085 votes) first, ahead of Sixth Avenue Cafe (4.5 from 210 votes), as the prompt asks (a rating from many votes is more reliable). Swapped Cafe D'hide (4.2, 877 votes) for Eat Street (4.2, 1,536 votes, 6th Block). | **Better**: the order follows how much the rating can be trusted. |
| S02 BTM, low, North Indian | 5 of 5, same order | Nothing; the five are tied on rating and price. The explanations are accurate and say which cuisine and price each has. | **Same.** The AI adds readable reasons, no new ranking. |
| S04 Anywhere, low, South Indian, quick service | 5 of 5 | Swapped #4 and #5 (Veena Stores at ₹150 above MTR at ₹250, same 4.5 rating): value for money. Said "the quick-service tag ensures fast ordering", which states a guess as a fact. | **Same ranking, slightly worse text** (an overclaim about a guessed tag). |
| S06 Koramangala, low, Italian, 4.5+ (rating and budget relaxed) | 4 of 5 | Dropped Pazzo (HSR, outside the area) for Eat Street (Koramangala 6th Block). Every explanation says that ₹600 is above the original low budget but within the relaxed range. | **Better**: keeps the results in the area the user asked for and explains the relaxation. |
| S07 Indiranagar, high, Chinese, 4.5+ (rating relaxed) | 4 of 5 | Dropped Yauatcha (4.6, 2,372 votes, MG Road, ₹2,800) for China Bistro & Lounge (4.4, 83 votes, Indiranagar). The summary and each explanation say which picks are below the original 4.5. | **Mixed**: stays in Indiranagar, but Yauatcha is the stronger restaurant by the data and the replacement has few votes. |
| S10 Indiranagar, high, Continental, table booking, "anniversary dinner" | 5 of 5, same order | Said that each pick fits or suits an anniversary dinner ("suitable for a special anniversary dinner" for one). The data says nothing about occasions. All five do have table booking. | **Same ranking, worse text** (an unsupported claim echoing the user's wish). |
| S11 Koramangala (area), North Indian, family-friendly (search widened) | 2 of 5 | Replaced Aligarh House (Koramangala, 4.4 from 109 votes, ₹400), eat.fit (BTM) and BOX8 with places in Koramangala blocks that carry the family tag and have more votes. All five say "family-friendly (inferred)". Three explanations add "ambience", "atmosphere" or "vibe" to that label. | **Better for the request** (nearer and family-tagged), **worse text** (the added "vibe" words are not in the data). |
| S12 Marathahalli, family-friendly and quick service | 4 of 5 | Chose by tag: family places first, then quick-service places. But the text under the Dock Frost'd card described 9D Foods (a different place with other numbers), and the summary named 9D Foods, which was not shown. | **Worse**: a wrong-restaurant explanation. This led to the check and the guard against it (Architecture 5.4, step 8). |
| S16 City Market, low, North Indian, unrated included | 2 of 5 | No candidate has a rating except one; the AI preferred cheaper unrated places and described each one honestly ("unrated, cost ₹200"). | **Same.** The data gives no basis to say either list is better. |
| S17 Electronic City, Charcoal Chicken, mostly unrated | 4 of 5 | Dropped Bamboo Shades (rated 2.8, ₹1,000, over the budget that was widened) from first place and put the in-budget unrated places first. The summary named Bamboo Shades as "excluded" (a hidden restaurant), and all five say "quick service, inferred" although the user did not ask for it. | **Better ranking** (respects the budget), **worse text** (a hidden name and an unrequested claim). |

**Where the AI is better:** it weighs a rating against its votes, keeps results in the requested area, respects the original
budget when the search was widened, uses the tags for extras, and explains each relaxation in the text.
**Where it is worse:** it adds claims the data cannot support ("ambience", "vibe", "ensures fast ordering", "suitable for an
anniversary"), occasionally names a restaurant that is not a pick, and once wrote the explanation of another restaurant.
All of these are about the text, not the choice of restaurants; the cards' facts always came from the data.
Phase 5 changed the prompt (version 2) and the validation to reduce them; see the Phase 5 note in the implementation plan.
