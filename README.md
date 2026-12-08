# PA Sales Analyser

**Forked from [MF Sales Analyser](https://github.com/rad247CI/MFSalesAnalyser) (MFSA) at commit 7ad5480, 8 December 2026, without its git history.** This repo is the version for PA. MFSA is left unchanged. Until the PA changes land, the rest of this README, the prompts and the sample text in the tests still describe Marshall Freeman. PA has its own Replit app, its own database and its own secrets. Never point it at MFSA's `DATABASE_URL`, and never copy Marshall Freeman call data into this repo.

## PA's AI review (draft, not yet run on real calls)

Pay Advantage's calls are mostly support calls, so the review (`prompts/classify_call.txt`) gives each conversation four answers:

- **Purpose:** Sales Enquiry, Sales Follow Up, Win Back, Onboarding, Client Support, Payer Support, Payment Check, Cancellation or Other.
- **Sale Type:** New Business (every sales purpose), Upsell (an existing client adding a paid product or feature), Retention (a client wanting to close their account) or None.
- **Outcome:** Committed, Buy In, Follow Up or No Commitment, defined for each sale type. New Business is Committed when the prospect starts or submits the application on the call, or says they already have. Not Relevant means no meaningful conversation; Not Sales means sale type None. Not Sales and None always go together.
- **Qualified:** whether Pay Advantage can serve them.

Only sales conversations (sale type not None) get the tool review and custom tests. On the Stats page each sample has a **Sale type** filter: none ticked counts new business, upsells and retention together, or tick one to analyse it on its own. The Calls page shows and filters by sale type. The analysis prompt (`prompts/analyse_all_sales.txt`) is still MFSA's.

*Text inherited from MFSA:* Analyses Marshall Freeman sales call transcripts for the influence techniques first built in Mia-3, and tests which behaviours are linked to the Prospect committing or buying in on the call.

**Status:** first working version. The app imports calls, runs the AI analysis and shows reports and stats. The prompts are drafts and have not yet been run on real calls.

## Running on Replit

1. In Replit, choose **Import from GitHub** and pick `rad247CI/PASalesAnalyser`. Don't Remix the MFSA Repl: a remix can bring over MFSA's database and secrets.
2. Add a new PostgreSQL database (Replit's **Database** tool). This sets `DATABASE_URL` automatically. Check that it isn't MFSA's database.
3. Add these in **Secrets**:

   | Secret | What it is |
   | --- | --- |
   | `OPENAI_API_KEY` | Your OpenAI API key |
   | `FLASK_SECRET_KEY` | Any long random string; keeps people logged in across restarts |
   | `ADMIN_EMAIL` | Email for the first admin account |
   | `ADMIN_PASSWORD` | Password for the first admin account (at least 10 characters) |
   | `OPENAI_MODEL` | Optional. Defaults to `gpt-4o` |
   | `ANALYSIS_WORKERS` | Optional. Calls analysed at once; defaults to 4 |
   | `CALL_TIMEZONE` | Optional. Time zone for showing, filtering and grouping call dates; defaults to `Australia/Sydney` |

4. Press **Run**, open the web view and log in with the admin email and password. The first admin is only created when there are no users, so `ADMIN_PASSWORD` can be removed afterwards.
5. On **Import & analyse**, upload the call export (.csv or .zip), then start the analysis. Try a small batch first (for example, Max calls = 20) and check the results on the **Calls** page before running everything.

**Deploying:** use a **Reserved VM** deployment (already set in `.replit`). The analysis runs in a background thread inside the app, which needs an always-on machine; autoscale deployments stop it.

**Cost:** each relevant conversation uses two AI requests (one for Not Relevant calls). Start with a small batch to see the cost per call before running all of them.

## Running locally

```
pip install -r requirements-dev.txt
pytest
python main.py
```

Without `DATABASE_URL` the app uses a local SQLite file, `local.db`.

## How the app works

1. **Import:** reads the headerless CSV (columns below), creates a call ID from the salesperson, start, end and phone, and skips calls already imported. Calls on the same (Sydney) day are joined into one conversation when they share a lead ID, or, when one or both has no lead ID, when they come from the same phone number (for example a dropped call and its callback, or a call and the prospect ringing back). Calls on two different leads are never joined. Each conversation is analysed once, using its calls' transcripts in time order, and shown as one row with the durations added.

**Times:** the source file's times are UTC (calls run from 22:00 to 07:00 UTC, which is business hours in Sydney). The app stores UTC but shows, filters and groups by Sydney date and time, so a call stamped 23:59 UTC on 1 April belongs to 2 April.
2. **Analyse:** if AI review is ticked, the classify prompt runs first and Not Relevant calls stop there. The analysis prompt then sees the transcript with every Salesperson sentence of two or more words numbered ([S1], [S2], ...), followed by the list of sentences the app thinks are questions (every sentence ending in "?" plus those that start like one, such as "So what made you call"). The AI answers the whole-call questions (greeting, reciprocity, Isit, Permission, anchor setter, assumptive frame), lists the Prospect's names, gives every listed question exactly one Type (factual, surface, hunting, content, importance, emotional, possibility, engagement, one of the six close types, or not_question) and exactly one Direction (down, up or neither), and lists any strong or weak mirrors. It does not count. The app (`app/tagging.py`) works out every count: Emotional Adjustment = every down or up question plus importance and emotional questions; Engagement includes every close; Down and Up phases are runs of down or up questions in a row (a neither question ends a run), with Depth and Height the longest runs; the pattern and pattern type follow from the order of the phases; name count is how often the Salesperson says a listed name. If the AI skips any listed question, the result is kept and an error is recorded. The call page shows each listed question with its Type and Direction, so every count can be checked. Echo, Pull questions and Push statements are counted in code from the transcript.
3. **Store:** every result records its prompt version (a fingerprint of the prompt file), model and temperature (0 unless the `OPENAI_TEMPERATURE` secret says otherwise). **Export analyses** on the Import & analyse page downloads every analysis result as one CSV. Editing a prompt makes a new version, so calls are re-run without losing the old results. Reports and stats use the newest result per call. To start again with a changed prompt, export everything first (Admin, Export all data: one CSV per table, every stored result with its prompt version), then tick Overwrite when starting the analysis: every call in the chosen range is re-run and its earlier results are replaced.
4. **Stats:** two samples, each defined by salespeople (some, all, or everyone except some), a date range, and which outcomes count as success versus which they are compared with (for example Committed vs Buy In, or Committed or Buy In vs Follow Up). Three modes: which tools are linked to success in Sample 1; Sample 1 vs Sample 2 on tool use and results (for one person vs the rest of the group, or before vs after); and tool use only. Each tool is split at its median into high and low use and tested against success with a 2×2 chi-squared (Yates correction); tool use between samples uses Mann-Whitney. The page warns when the samples overlap or use different success definitions. The comparison table shows, for each tool, whether use differs and whether success differs between the samples (Yes: S1 > S2, Yes: S1 < S2 or No: S1 ≈ S2, with a direction only when the difference passes the confidence level), and one of seven interpretations: Changed and matters (the tool is linked to success and the more successful sample used it the way that works), Changed, works against (linked to success, but the more successful sample used it the wrong way), Changed, not linked to success (use and success both differ but the tool itself is not linked to success), Changed but no result impact, No change but result differed, Did not change meaningfully at all, or Too small to analyse (fewer than 10 conversations across both samples used the tool). Results show a confidence figure (100% minus p), which never rounds up to 100% (p = 0.0041 shows 99.6%; anything above 99.9% shows 99.9%). The user picks the confidence level to act on (95%, 90%, 80% or 70%; default 80%), because for improving calls a lower bar than academic 95% can be worth acting on. Count tools can be measured as totals per conversation or as uses per 10 minutes of call (count divided by the conversation length), so long calls do not score high just for being long; the CSV export includes both. A regression mode fits a logistic regression of success on each count tool, showing how much each extra use multiplies the odds and the predicted chance of success at low, typical and high use, optionally holding call length constant. Each regression also checks for a sweet spot: a likelihood-ratio test of adding uses-squared, the peak position when the curve bends down within the observed range, and a residual table of actual vs straight-line predicted success in five groups from low to high use. q-values (Benjamini-Hochberg adjusted p) are shown beside p on every table. Each sample can be filtered by tool use (for example only conversations with at least 1 Hunting question). The regression mode shows success at 0, 1, 2, 3, 4 and 5+ uses for low-count tools, and in round-number bands sized to the data for high-count tools such as Pull questions; the last band holds every call above its lower limit. Each tool also gets a graph: bars for actual success at each number of uses, a line for the straight-line prediction, and a dashed line for the overall success rate. Each graph has its own Trend menu (Used for none vs used, Straight, Sweet for a hump, Sour for a dip, Step) that redraws the line instantly; a page-wide setting picks the starting choice. Step fits a separate straight line, with its own intercept, either side of an elbow column chosen on the graph (default: half the columns each side, 3 and 3), so the trend can jump. There is no automatic elbow search; every possible elbow is pre-computed from stored results. The regression view opens with three questions per tool: did they do it at all (none vs used), if they did is more better (regression on the conversations that used it), and is there a sweet spot (hump) or sour spot (U) among those conversations. High-count bands show zero separately when at least 30 conversations have none, then 1-based bands (for example 0 | 1-10 | 11-20). Every graph shows success by number of uses; its Trend menu starts with Used, which switches to none vs used bars. The app also reports the biggest jump: the cut-off where success changes most between calls below and above it, for tools that behave like two groups (such as Pull questions). Curve wording distinguishes sweet spots, sour spots (U shapes), accelerating and levelling-off responses.

**Echo and Pull not Push rules:** turns by the same speaker are joined first, because the transcription splits speech when people talk over each other. An echo is the Salesperson's first 2 or 3 words matching the Prospect's last 2 or 3 words. One-word matches such as "Yes" / "Yes" don't count. Pull questions are the Salesperson's sentences of 2 or more words that end in a question mark; Push statements are their other sentences of 2 or more words (named Pull statements in Mia-3). Question share = Pull questions / (Pull questions + Push statements), shown as a percentage and grouped into percentage bands in the stats; it is calculated from the stored counts, so it needs no extra analysis. The database column was renamed from pull_statements to push_statements; existing databases are renamed automatically on start, keeping their data.

## Scope

**In scope**
- A database of sales call transcripts with call ID, salesperson, date, duration, direction and lead ID.
- AI analysis of each call for the same 31 influence measures as Mia-3, plus Echo and Pull not Push counted from the transcript.
- An AI step that sorts each call into Committed, Buy In, Follow Up, No Commitment or Not Relevant. This is the outcome for the stats.
  - **Committed:** on the call, the Prospect gave their ABN, address and bank details, gave direct debit authority, or said they had signed.
  - **Buy In:** the Prospect agreed to go ahead or promised to sign or provide their details, but did not do any of the Committed actions on the call. Giving only some details (for example ABN and address but no bank details) is not enough on its own. Hesitation, such as needing another approval or wanting it in writing to discuss first, is Follow Up.
- Reports with CSV export, login and admin.
- Chi-squared analysis of which behaviours are linked to commitment or buy-in, and S1 vs S2 comparisons of behaviour and results.

**Future scope**
- The learning neural net.

**Out of scope**
- A real-time endpoint for live calls.
- Coaching users.

## Structure

| Path | Contents |
| --- | --- |
| `main.py` | Starts the app |
| `app/fields.py` | The one list of measures: database columns, labels and how each converts to a number for stats |
| `app/db.py` | Database tables |
| `app/importer.py` | CSV import |
| `app/transcript.py` | Splits transcripts into turns and counts Echo, Pull questions and Push statements |
| `app/llm.py` | OpenAI client |
| `app/analysis.py` | Runs the two AI steps in the background |
| `app/stats.py` | Chi-squared and Mann-Whitney tests |
| `app/auth.py`, `app/routes.py`, `app/templates/` | Login, pages and admin |
| `tests/` | Tests, including stats checked against hand-worked results |
| `prompts/analyse_all_sales.txt` | Analysis prompt: whole-call answers, Prospect names and sentence tags as JSON |
| `prompts/classify_call.txt` | Separate prompt that decides whether the Prospect committed, bought in or neither (the stats outcome) |

## Source data

The first extract (`SalesCallTranscripts05Nov26.csv`, not in git) has 3,873 calls from 31 March to 5 November 2026. It is comma-separated with no header row and 24 columns. Later extracts (from 11 November 2026, four salespeople) have a header row and 26 columns, with two wrap-code columns after the salesperson; the importer finds the columns by name, skips the hidden __MACOSX file in Mac zips, and recognises calls already imported. Both layouts also carry the CRM's sale record (HasSale, ValidSale, SaleAfterCall, DateSold, SaleAmount, SaleCancelled), which is stored on each call; SaleAmount such as "$504.16 / $262.16" is kept as text and as two numbers. **PA:** on the Stats page, success defaults to the AI review outcome, because PA's call export has no CRM sale data. CRM record stays as an option for when sale data is joined in later (the page notes when none is imported): a conversation then counts as a success if any of its calls has SaleAfterCall = 1 (the lead bought after the call) or HasSale = 1 with SaleAfterCall = 0 (sold on the call), and conversations with no sale data are left out. Correcting an AI Committed against the CRM only happens once some CRM sale data exists; with none, the AI review stands. The AI review (classification) step is off by default when starting an analysis; tick Run AI review to include it. In the headerless layout the columns used are:

| Col | Field | Status |
| --- | --- | --- |
| 0 | Salesperson | Confirmed |
| 1 | Call start | Confirmed |
| 2 | Call end | Confirmed |
| 3 | Duration in seconds | Confirmed |
| 4 | Direction (inbound or outbound) | Confirmed |
| 5 | Prospect phone (stored only as a keyed hash, `phone_hash`; set `PHONE_HASH_KEY` once and keep it) | Confirmed |
| 6 | Lead ID (matched by phone; `NULL` for 924 calls with no single match) | Confirmed |
| 23 | Transcript, one line with inline `internal:` and `external:` speaker labels | Confirmed |

Columns 7 to 22 are ignored and not imported; their meaning is unknown. The file has no wrap code.

## Design decisions so far

- **Separate analysis from source data.** Calls and analysis results go in separate tables linked by call ID. Each analysis row records the prompt version and AI model, so prompts can be improved and re-run without losing earlier results.
- **The outcome is the AI's judgement of commitment.** With no wrap code or reliable recorded result, the classify prompt decides whether the Prospect committed or bought in on the call (two levels; see Scope). A recorded outcome, such as a signed-clients list by lead ID, can be added later.
- **AI outcomes run separately.** Both AI outcome steps run apart from the behaviour analysis, so knowing the result does not colour the counts.
- **Every meaningful conversation is analysed.** Only voicemail, wrong person, wrong number and similar calls are excluded. A call counts even with no pitch or close.
- **Exact column names in the stats.** Mia-3's stats code matched columns by partial name. This app uses exact names, and the chi-squared results will be checked against hand-worked test data before use.
- **No secrets or transcripts in git.** See `.gitignore`. Secrets go in Replit Secrets.

## Open questions

- [ ] Where the transcript database lives, who controls it and how the app connects.
- [ ] A recorded outcome (for example signed clients by lead ID) to check the AI commitment judgement against.
- [ ] Whether to also record each call's Because and buyer type (Price Cruncher or Loss Avoider).
- [x] Sample transcripts received (3,873 calls).
- [x] Lead ID available (column 6).
- [x] Stats outcome: the AI's judgement of Committed or Buy In on the call.

Based on [Mia-3](https://github.com/rad247CI/Mia-3), which is left unchanged.
