# PA Sales Analyser: working brief

Rebuilt on 2026-12-09 from the repo alone (README.md, replit.md, prompts/, main.py, app/, tests/, .agents/memory/ and the full git log, 10 commits from `1228881` to `bd1a9c2`). The earlier chat history is not available. Anything marked **INFERRED** is my reading of the evidence; it is not stated anywhere in the repo.

## 1. What the app does and who uses it

A Flask web app that imports Pay Advantage (PA) phone-call transcripts, runs two AI reviews on each conversation and reports which salesperson behaviours ("tools") are linked to success.

- **Success review** (`prompts/classify_call.txt`) gives each conversation a Purpose, Sale Type, Outcome and Qualified.
- **Tool review** (`prompts/analyse_all_sales.txt`) gives each conversation the 31 influence measures that come from Mia-3. Echo, Pull questions and Push statements are counted in code.
- **Stats page:** chi-squared, Mann-Whitney and logistic regression of tool use against success, with Sample 1 vs Sample 2 comparisons (one person vs the group, before vs after).
- **Custom tests:** ad-hoc AI questions run over sales conversations (`app/custom.py`).

**Who uses it:** Pay Advantage. Its calls are "mostly support calls" (README). Commit `934fd9b` says "Rob to review the prompt before it goes live". The memory notes quote "the user" defining terms. **INFERRED:** Rob (rdew) is the owner and analyst, and the people analysed are PA's sales and support staff. The repo says nothing about other users.

### How it differs from MF Sales Analyser (MFSA)

`1228881` "Fork MF Sales Analyser for PA" copied rad247CI/MFSalesAnalyser at `7ad5480` without its history. MFSA analyses Marshall Freeman, a debt-collection business, and was left unchanged. PA has its own Replit app, database and secrets. The README says never to point PA at MFSA's `DATABASE_URL` and never to copy MF call data into this repo.

What has changed since the fork:

| Area | MFSA | PA | Commit |
| --- | --- | --- | --- |
| Import | `SalesPerson` + `LeadEntityID` required; CRM sale columns | `UserName` accepted, lead ID optional, no sale columns, `UserID` ignored | `71aa1b5` |
| Conversation joining | same day + same lead ID, or same phone when there is no lead ID | phone number only (no lead ID); "anonymous" numbers are never joined | `71aa1b5` |
| Stats success default | CRM record | AI review (CRM is still an option) | `7c763bd` |
| Purposes | Pitch / Follow Up / Remarketing / On Board / Other | 9 purposes (see section 4) | `934fd9b` |
| Sale Type | none | New Business / Upsell / Retention / None | `934fd9b` |
| Outcomes | 5 | the same 5 + Not Sales | `934fd9b` |
| Tool review scope | every relevant conversation | sales conversations only (Sale Type not None) | `934fd9b` |
| Analysis prompt | debt-collection wording; Becauses Relationship / Reputation / Revenge | payments wording; Becauses Cost / Cash Flow / Customer Experience / Card / Client Experience / Chargeback; same measures and JSON | `d2f502c`, `d58ab46` |
| Branding | "MF Sales Analyser" | "PA Sales Analyser" in the title and nav | `420e08c` (Replit Agent) |

## 2. Stack, running on Replit, how updates arrive

- **Stack:** Python 3.12 (`.replit` module `python-3.12`), Flask 3, SQLAlchemy 2, PostgreSQL 16 on Replit (`DATABASE_URL`) with SQLite `local.db` as the local and test fallback, pandas/numpy/scipy for the stats, and the OpenAI API via `requests` (`app/llm.py`, default model `gpt-4o`, temperature 0 unless `OPENAI_TEMPERATURE` is set). Gunicorn in deployment.
- **Entry point:** `main.py`, which calls `app.create_app()`. Dev serves `python main.py` on `0.0.0.0:5000` ("Start application" workflow; the Run button runs `pip install -q -r requirements.txt && python main.py`).
- **Deployment:** Reserved VM (`deploymentTarget = "vm"`), gunicorn with **1 worker and 8 threads**, timeout 180. One worker is required because analysis-job state lives in process memory (`analysis.Runner`). Autoscale would stop the background thread.
- **Secrets:** `OPENAI_API_KEY`, `FLASK_SECRET_KEY` (or `SESSION_SECRET`), `ADMIN_EMAIL` and `ADMIN_PASSWORD` (used only when no users exist), and optionally `OPENAI_MODEL`, `ANALYSIS_WORKERS` (default 4), `CALL_TIMEZONE` (default `Australia/Sydney`) and `PHONE_HASH_KEY` (set once and keep).
- **Replit rules (replit.md):** don't swap Postgres for SQLite; don't run real AI analysis as a smoke test (it costs money and sends transcripts out); check signed-in pages through tests, never by bypassing login; run the production persistence audit before publishing; publishing is a separate action the user takes.
- **Updates to Replit:** replit.md says "Always push automatically when you make commits in this project." Replit Agent commits appear on main (`36158b6`, `f13ad37`, `420e08c`), and `bd1a9c2` merges the Replit Agent commit `420e08c` with the prompt commit `d58ab46`. **INFERRED:** GitHub main is the shared copy. Work done elsewhere is pushed to GitHub, and the Replit workspace pulls it (and pushes its own commits) through its Git pane. That is why both sides commit to main and why a merge was needed.
- `36158b6` removed the `postgresql-16` module from `.replit` and `f13ad37` put it back three minutes later, so the net change is nil.

## 3. Data inputs and outputs

**Input:** a call export as .csv, or a .zip of them (Mac `__MACOSX` entries are skipped). `app/importer.py` accepts three layouts:
- MFSA headerless (24 columns) and MFSA with headers (26 columns, including CRM sale columns). Both are kept from the fork.
- **PA export (`71aa1b5`):** a header row with `UserName, UserID, CallStarted, CallEnded, CallDurationInSeconds, CallDirection, ExternalPhone, TranscriptionText`. It has **no lead ID and no sale columns**. `UserName` is the salesperson; `UserID` is ignored.

Details:
- Times in the file are UTC. They are stored as UTC and shown, filtered and grouped in Sydney time (`app/localtime.py`).
- The phone number is never stored, only a keyed hash (`phone_hash`, `app/phone.py`). It is still part of the call ID.
- Calls on the same Sydney day with the same phone hash are joined into one conversation. "anonymous" numbers have no digits, so they get no hash and are never joined.
- Transcripts use inline `internal:` (Salesperson) and `external:` (Prospect) labels.
- Test coverage: `tests/test_app.py::test_pa_export_layout_imports_without_lead_id_or_sale_columns`.

**Outputs:**
- **Calls** page with filters and CSV export (outcome, purpose, sale type, measures).
- **Call** page showing each listed question's Type and Direction, plus the evidence quotes.
- **Stats** page and CSV.
- **Import & analyse** page, with "Export analyses" (every result, with its prompt version) and the prompt-version comparison and purpose checks.
- **Admin:** "Export all data", one CSV per table.

Every result row records its prompt version (sha256 of the prompt file, first 12 characters), model and temperature. Editing a prompt therefore creates a new version without overwriting the old results.

## 4. The analysis prompts

### Success review: `prompts/classify_call.txt` (rewritten in `934fd9b`; draft)

- **Purpose** (why the call was made). Sales purposes: **Sales Enquiry, Sales Follow Up, Win Back**. Non-sales purposes: **Onboarding, Client Support, Payer Support, Payment Check, Cancellation, Other**.
  - A prospect who starts the application on the call keeps the sales purpose.
  - A client asking to add a product is Client Support, and the selling is captured by Sale Type.
- **Sale Type:**
  - **New Business:** every sales purpose.
  - **Upsell:** an existing client discussed adding a paid product, feature, plan or payment method.
  - **Retention:** the client wanted to close the account. Every Cancellation call is Retention.
  - **None.**
  - When more than one fits, the order is New Business > Retention > Upsell.
- **Outcome:** Not Relevant / Not Sales / Committed / Buy In / Follow Up / No Commitment, with Committed and Buy In defined per sale type:
  - *New Business:* Committed = clicked Get Started or created a login, started or submitted the application, gave ABN, bank or director details, or says they already have. For Win Back, asking to reopen the account also counts. Buy In = agreed or promised to apply without doing any of those.
  - *Upsell:* Committed = agreed to add it, or it was set up or applied for on the call. Buy In = says they will add it, but not now.
  - *Retention:* Committed = decided to keep the account. Buy In = agreed to hold off closing while something is tried.
  - Not Sales goes with Sale Type None and only with it. Code enforces this: `analysis.parse_classification` forces the pair, and `test_not_sales_and_sale_type_none_always_go_together` tests it.
- **Qualified:** Yes / No / Ignored. **No** conversations are left out of Stats, so they never count as a fail (`stats.build_dataset`, `exclude_unqualified`).
- **Pipeline:** Not Relevant and Not Sales get **no tool review and no custom tests** (`NO_TOOL_REVIEW`).

### Tool review: `prompts/analyse_all_sales.txt` (`d2f502c`, then `d58ab46`)

`d2f502c` changed only the wording, from debt collection to payments: examples, the definition of Commitment, the Anchor examples, the Down and Up examples, and the factual, hunting and engagement scope. The measures, the Type and Direction lists, the precedence order and the JSON keys are **identical to MFSA's**. Two tests enforce that the JSON keys and choice values match `app/fields.py`: `test_prompt_json_keys_match_the_fields_exactly` and `test_choice_values_in_prompt_match_field_choices`.

The measures:
- **Greeting:** Rapport, Prospect Reciprocity, Salesperson Reciprocity.
- **Name use:** Isit, Permission, Prospect Names.
- Anchor Setter and Assumptive Frame.
- Every listed question gets a Type and a Direction. Types: factual, surface, hunting, content, importance, emotional, possibility, engagement, the close types (direct, either, leaving, open, solo, contingent) and not_question. Directions: down, up, neither.
- Strong and weak mirrors.

All counts are worked out in code (`app/tagging.py`): Emotional Adjustment, Engagement (including closes), Down and Up phases, Depth and Height, the pattern, and name count.

**Becauses** (the Prospect's Because sits inside the *hunting* definition):
- MFSA: Relationship, Reputation, Revenge.
- PA in `d2f502c`: Cost, Cash Flow, Customer Experience.
- `d58ab46` added three more:
  - **Card:** which payment types they can take and control, for example defaulting customers to direct debit.
  - **Client Experience:** how little work collecting payments is for the client, for example recurring debits, one-link authorisation, Xero reconciliation and smart reminders.
  - **Chargeback:** protection such as 3D Secure 2, which moves fraud-chargeback liability. It does not stop disputes.
- Becauses only steer which questions count as hunting. They are **not recorded as a field**. Recording the Because is an open README question.

### How the PA measures line up with MFSA's

| MFSA | PA |
| --- | --- |
| Pitch | Sales Enquiry |
| Follow Up | Sales Follow Up |
| Remarketing | Win Back |
| On Board (AI purpose) | Onboarding (AI purpose) |
| Committed / Buy In / Follow Up / No Commitment / Not Relevant | the same, defined per sale type, plus Not Sales |
| (no sale type) | New Business, Upsell, Retention |
| 31 tool measures | the same 31 |

- **INFERRED** from the purpose and stats wiring: in `sequence.py`, Pitch/Follow Up/Remarketing became Sales Enquiry/Sales Follow Up/Win Back in `SELLING`.
- Code still sets the separate label **"On Board"** (`sequence.ON_BOARD`) on conversations after a CRM sale. It never fires without CRM data.

## 5. Stats logic: what counts as success

- `7c763bd`: `routes.success_source` now defaults to **"ai"**. The AI review's outcomes count as success: Committed by default, compared with Buy In, Follow Up and No Commitment. The user can change both lists per sample.
- **CRM record** is still an option. The radio button says "(no CRM sale data imported yet)" when `sequence.has_crm_data` is false. With CRM data, a conversation is a success if any call has SaleAfterCall = 1, or HasSale = 1 with SaleAfterCall = 0. Conversations without sale data are left out.
- **Correcting AI Committed against the CRM** (`sequence.committed_checks` and `correct_committed`, using `FOLLOW_UP_DAYS = 21`) returns nothing when no CRM data exists, so the AI review stands. Test: `test_without_crm_data_ai_committed_is_never_corrected_and_stats_says_so`.
- **Sale Type filter** (`934fd9b`): with none ticked, New Business, Upsell and Retention count together; tick one or more to analyse them separately. Not Relevant, Not Sales, Qualified = No and On Board are always left out (`stats.RELEVANT`, `build_dataset`).
- The rest of the stats engine is unchanged from MFSA: medians, 2×2 chi-squared with Yates, Mann-Whitney, Benjamini-Hochberg q-values, logistic regression with sweet-spot and step trends, a confidence threshold (default 80%) and per-10-minute rates. The README describes it in full.

## 6. Decisions already made (evidenced)

| Decision | Evidence |
| --- | --- |
| Fork without history; MFSA unchanged; separate Replit app, database and secrets; no MF data here | `1228881`, README |
| Sample names in the transcript tests are made up | `1228881` message |
| Accept PA's `UserName` layout; lead ID optional; join conversations by phone only; never join "anonymous" | `71aa1b5` |
| Success defaults to the AI review; CRM optional; no CRM correction without CRM data | `7c763bd` |
| Nine PA purposes; Sale Type added; outcomes defined per sale type; Not Sales ⇔ Sale Type None | `934fd9b` |
| Only sales conversations get the tool review and custom tests | `934fd9b` (`NO_TOOL_REVIEW`, `custom.target_ids`) |
| Custom tests default to every sales conversation, not to chosen purposes (`CUSTOM_PURPOSES = []`) | `934fd9b` |
| Analysis prompt keeps MFSA's exact measures and JSON; only the wording changes | `d2f502c` |
| PA Becauses: Cost, Cash Flow, Customer Experience, Card, Client Experience, Chargeback | `d2f502c`, `d58ab46` |
| App branded "PA Sales Analyser" | `420e08c` |
| Push automatically after commits | replit.md (in the fork `1228881`) |
| One gunicorn worker; Reserved VM | `.replit`, replit.md (inherited) |
| "Committed" is shown as "AI review: Sale", kept distinct from CRM sales | `.agents/memory/ai-sale-terminology.md` (inherited) |
| Conversations ≠ pitches (new enquiries) | `.agents/memory/pitch-definition.md` (inherited) |

## 7. Open items

**Drafts and prompts not yet run on real calls**
- The success review prompt is a draft that hasn't been run on real calls (`934fd9b` title, README heading). "Rob to review the prompt before it goes live" (`934fd9b`).
- README: "The prompts are drafts and have not yet been run on real calls."
- The tool-review prompt's PA wording (`d2f502c`, `d58ab46`) hasn't been run on real PA calls either. **INFERRED:** nothing in the repo records a run.

**Leftover Marshall Freeman text (found by reading; not marked as TODOs)**
- **`app/custom.py` `PROMPT`** still tells the AI the call is "a Marshall Freeman Salesperson and a Prospect who may want debt collection services". This goes to the AI on every custom test, so custom-test answers on PA calls are framed wrongly. It is the only leftover that changes AI output.
- README: says "The analysis prompt (`prompts/analyse_all_sales.txt`) is still MFSA's". That has been stale since `d2f502c`. Scope, the Committed and Buy In definitions, Source data and Design decisions still describe MF. The README itself says this: "Until the PA changes land, the rest of this README… still describe Marshall Freeman."
- Comments and docstrings: `app/transcript.py` (docstring), `app/db.py` (Qualified comment), `app/templates/_custom_macros.html` (placeholder about "the debt").
- Tests: sample transcripts in `tests/test_transcript_and_fields.py`, `tests/conftest.py` and `tests/test_app.py` still use MF debt-collection text.
- `app/analysis.py` module docstring step 1 mentions only Not Relevant stopping the run, but Not Sales stops it too.
- `sequence.FOLLOW_UP_DAYS = 21` is calibrated on "Ryan's data" (MF). It only matters once CRM data exists.

**Known gaps from the missing lead ID**
- "Does the AI's purpose match the lead history?" (`review_check.purpose_vs_history`) shows every call under "No lead ID" until a lead ID is added (`analyse.html` note, `934fd9b`).
- Because joining is by phone only, two different businesses ringing from one number on the same day would be joined. **INFERRED** from `importer.conversation_groups`.
- No CRM sale data, so success rests on the AI review alone. README open question: a recorded outcome to check it against.

**Other**
- The README's open questions are still unticked: where the transcript database lives; a recorded outcome; whether to record each call's Because and buyer type.
- The analysis run's progress counter counts Not Relevant and On Board but not Not Sales; those conversations show only as "done" (`analysis.Runner._run`). **INFERRED** to be cosmetic.
- No TODO, FIXME or XXX markers anywhere in `app/`, `tests/` or `prompts/`.

**Tests (run 2026-12-09 in this cloud session)**
- **109 passed, 0 failed, 0 skipped** in about 20 s with `python -m pytest -q`: test_app 46, test_stats 35, test_transcript_and_fields 14, test_custom 5, test_call_summary 4, test_database_config 3, test_llm 2.
- The run used Python 3.13 (Replit uses 3.12) with `DATABASE_URL` unset, so SQLite. The PostgreSQL path wasn't exercised.
- Missing tests:
  - No test checks that `classify_call.txt`'s JSON keys and choices match `parse_classification`, `PURPOSES`, `SALE_TYPES` and `OUTCOMES`, the way the analysis prompt is checked.
  - No test covers the custom-test prompt wording.
  - No test checks that the prompts give sensible answers on real PA calls. That would need a labelled sample.
