# notes.md — Rebuilding the Tata Play Retention & Support Copilot from scratch

Audience: someone with Python experience who has only the two supplied files (`generate_data.py`, `mock_llm.py`) and `initialPlan.md`. Follow the sections in order. Reported numbers are in `README.md`; this file is the *how* and the *why*.

## 0. Current status (as of 2026-12-05)

| Plan part | State | Gate result |
|---|---|---|
| A data foundation | done | counts match except recharge status split / revenue (generator quirk) |
| B churn model | done | cost ✔ 73,500 ≤ 74,160 · recall ✔ 0.951 · **F1 ✘ 0.460 < 0.50** |
| C segments/spend/priority | done | files ✔ · hand-vs-`predict` ✔ · **≥9 churners in top 15 ✘ (4)** |
| D copilot | done | all outputs ✔ · mock needed workarounds · briefs came from rule fallback |
| README, notes | done | |
| Git | **nothing committed after the first commit**; files are staged/untracked | commit when ready |

The two failed gates are *data/generator* limitations, not bugs (§9). I reported them rather than tuning on test data.

## 1. Prerequisites

* Linux/macOS shell, Python 3.10+ (built and run on 3.10.12; the plan suggests 3.11/3.12, which also work). The command is `python3`; inside a venv use `python`.
* No network is needed after `pip install`. No API keys.
* Optional: network once if you want the Chroma ONNX embedder (§7.3).

## 2. Repository skeleton

```
.
├── generate_data.py   mock_llm.py      # SUPPLIED — never edit
├── initialPlan.md     README.md   notes.md   requirements.txt   .gitignore
├── features.py        build_data.py    sql/queries.sql
├── train_churn.py     segment_and_spend.py
├── llm_client.py      support_copilot.py   copilot.py
├── tests/test_pipeline.py   tests/conftest.py
├── data/{raw,clean,policies}/   data/tataplay.db
└── outputs/
```

1. `git init` (or clone), copy the two supplied scripts and `initialPlan.md` into the root.
2. `.gitignore`: `.env`, `.venv/`, `venv/`, `__pycache__/`, `*.pyc`, `.DS_Store`.
3. Environment:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install pandas==2.2.2 numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1 joblib==1.4.2 \
               pydantic==2.14.4 langchain-core==1.7.7 chromadb==1.5.9 requests
   pip freeze > requirements.txt   # or keep the curated file in the repo
   ```
   The originally pinned `numpy 1.26.4 / pydantic 2.7 / langchain-core 0.3.8 / chromadb 0.5.14` are older than what the code was tested with. The Chroma API changed (`configuration={"hnsw": {"space": "cosine"}}` is the 1.x form; 0.5.x uses `metadata={"hnsw:space": "cosine"}`) and `chromadb` needs `EmbeddingFunction` subclasses to define `name()` and `get_config()`. If you pin old versions, adjust `build_collection` and `HashEmbedding` in `support_copilot.py`.
4. `python generate_data.py` → last line must be `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. It is deterministic (seed 7) and rewrites `data/raw/*` and `data/policies/*`. Raw data is immutable input: never edit it by hand.

## 3. Part A — `build_data.py`, `sql/queries.sql`

What the script does, in order:

1. **Audit** raw subscribers/recharges: shape, dtypes, missing count and %, duplicates, invalid ages, city/`auto_renew`/status variants, unparsable amounts, unknown subscriber IDs.
2. **Clean subscribers:** `drop_duplicates()` (15); map the 7 city spellings to canonical names via a lookup dictionary (`CITY_MAP`, includes aliases such as Bengaluru→Bangalore, Calcutta→Kolkata, Poona→Pune); map `auto_renew` yes/true/y → `Yes`, no/false/n → `No`; ages outside 10–100 → missing (7). **Nothing is imputed** (`missing_values_imputed: 0`).
3. **Clean recharges:** drop exact duplicates (60), drop IDs not in subscribers (10), lower-case `status`, parse `recharge_date`, `pd.to_numeric(amount, errors="coerce")`; each unparsable amount (364) is replaced by *that subscriber's* `monthly_recharge_inr`.
4. Save `data/clean/{subscribers,recharges,plans}.csv` (plans copied unchanged).
5. Rebuild `data/tataplay.db` (delete if present, then `to_sql` for the three tables) and execute the four statements in `sql/queries.sql`:
   1. revenue by plan (successful only); 2. subscribers with no successful recharge (`LEFT JOIN … WHERE r.recharge_id IS NULL`); 3. city ranking with `RANK`, `DENSE_RANK`, `ROW_NUMBER`; 4. TP00010 running total (`SUM(amount) OVER (ORDER BY recharge_date, recharge_id)`).
   The runner splits the file on `;`, so **do not put semicolons inside SQL comments or strings**.

Checkpoint: 2,400 subs, 12,985 recharges, 364 rebuilt, 76 never-successful, TP00010 final total 2,490. The success/failed/pending split (11,176/1,504/305) differs from the brief (11,442/1,422/121) — see §9.

## 4. Part B — `features.py`, `train_churn.py`

### 4.1 `features.py` (shared; also imported by Parts C and D)
* `build_features()` → 2,400 rows: `subscriber_id`, 12 numeric, 4 categorical, `churned`.
* Window: `2026-03-31` minus 183 days through `2026-03-31`. Per subscriber: successful count, failed count, total count, mean/max/sum amount, days since last *successful* recharge, `recharge_frequency = total/6`, `failed_recharge_rate`. Subscribers with no recharges in the window get zeros; `days_since_last_successful_recharge` stays **missing** (imputed later inside the pipeline).
* `include_leakage=True` appends `closure_request_logged` and `next_cycle_recharge_inr` — only the leakage experiment uses it. They are listed in `LEAKAGE_COLUMNS` and never reach a production model.

### 4.2 `train_churn.py` steps
1. Split with seed 42: `train_test_split(test_size=0.20, stratify)` then `test_size=0.25` of the remainder → **1,440 / 480 / 480**, churners 308/103/103. Assert these if you rebuild.
2. One `ColumnTransformer`: numeric = median impute → `StandardScaler`; categorical = most-frequent impute → `OneHotEncoder(handle_unknown="ignore")`. Always inside a `Pipeline` so it is fit on training rows only (re-fit per CV fold). 30 output columns.
3. Leakage experiment (separate from saved artifacts): RF(100, depth 10) with vs without the two columns.
4. Baselines (validation, threshold 0.5): logistic, unrestricted tree, forest. Tree depth sweep 1–10 (train accuracy next to validation F1).
5. CV on training only, `StratifiedKFold(5, shuffle=True, random_state=42)`, scoring F1: logistic `C ∈ {0.01, 0.1, 1, 10, 100}`; forest grid `n_estimators {100,300,500} × max_depth {None,5,10} × min_samples_split {2,5,10,15,20}` = **45 combos, 225 fits** (the brief's exact grid was unavailable; this grid has the required size).
6. Refit the best of each on the training set; on validation sweep thresholds 0.10…0.90 step 0.05, cost = `1200·FN + 300·FP`. Select forest unless its validation cost is >5% worse than logistic. Only the *selected* model/threshold is evaluated on test, once, against no-action (`1200 × churners`) and offer-everyone (`300 × non-churners`).
7. Save `outputs/churn_model.joblib`, reload and assert identical probabilities, write `outputs/test_scores.csv` (`subscriber_id, churn_probability, churned`, 480 rows) and `outputs/churn_summary.json` (everything the README quotes).

Runtime ≈ 2.5 min (the 225 forest fits). The script is deterministic; reruns reproduce the same numbers.

## 5. Part C — `segment_and_spend.py`

1. Standardise `tenure_months`, `weekly_viewing_hours`, `monthly_recharge_inr` on all 2,400 rows. KMeans K=2…8, `n_init=10`, seed 42; record inertia + silhouette. **K choice rule coded:** highest silhouette among K ∈ {3,4,5}, ties → smaller K. (Result K=4.)
2. Profile clusters (size, mean tenure/hours/recharge, churn rate). Naming: highest mean recharge = **Premium**; of the rest, highest churn = **At-Risk**; others get `Established|Newer` × `Heavy|Light-Viewing` from medians. Cluster IDs are arbitrary — the segment *name* is stored.
3. Hand check: scale (4, 15, 520) with the fitted scaler, Euclidean distance to each `cluster_centers_`, `argmin` must equal `kmeans.predict` (asserted).
4. `outputs/segments.csv` (`subscriber_id, cluster, segment_name`, 2,400 rows).
5. Correlation of tenure, hours, monthly recharge and plan price; list |r|>0.9 (monthly recharge vs plan price = 0.967, because the generator sets recharge = plan price ± 100). *Assumption: the brief's "four viewing variables" were not available; I used these four.*
6. Spend model on **non-churned** subscribers only, target `next_cycle_recharge_inr`, 80/20 split seed 42. Seven features (assumption, no leakage columns): tenure, hours, monthly recharge, plan price, successful count, failed count, auto-renew (0/1). `StandardScaler` + Linear / Ridge / Lasso; alpha grid `[0.001,0.01,0.1,1,3,10,30,100,300,1000]`, 5-fold CV, R² scoring. Report CV R², test R²/MAE/RMSE, Lasso zero coefficients, and the stability study (5 random 80% subsamples of the training set, SD of each coefficient for Linear vs Ridge α=30).
7. Priority: Ridge pipeline predicts spend for the 480 test subscribers (clipped at 0), `risk = churn_probability × predicted_spend`, top 15 → `outputs/retention_priority.csv` (`rank, subscriber_id, churn_probability, predicted_next_recharge_inr, expected_revenue_at_risk_inr, churned`). Outcomes in this file are known test labels — it is an evaluation artifact, not a forecast.
8. `outputs/segment_spend_summary.json` stores all numbers.

## 6. Part D-1 — `llm_client.py`

* `call_llm(messages, temperature=0.0, max_tokens=300) -> str`; headers `Authorization: Bearer <key>` / `Content-Type: application/json`; payload `{model, messages, temperature, max_tokens}`.
* 200 → text (`LAST_FINISH_REASON` records `"length"` on truncation); 400/401/404 → `LLMBadRequest/LLMAuthError/LLMNotFound`; 429 → up to 3 retries, `time.sleep(0.05 * 2**n)` for n=0,1,2, then `LLMRateLimited`. Counters `RETRY_COUNT`, `reset_stats()`.
* `LLM_MODE=live` switches to `requests.post(os.environ["LLM_BASE_URL"], …)` with key from `LLM_API_KEY`. Never called, never stored.
* **Mock defects and the workaround (important):** the supplied `mock_llm.post` (a) raises `UnboundLocalError` on every call because it assigns `NEXT_STATUS_CODE`/`REMAINING_429S` without `global`, and (b) calls `_classification_response(subject, description, raw)` with 3 args though it takes 2. Because the supplied file must not change, `_patch_mock_if_broken()` runs at import: it probes `post`, and if it fails it recompiles `post` from `inspect.getsource` with a `global` line (same module globals so `reset()` and flags work) and wraps `_classification_response` to accept the third argument. `llm_client.MOCK_PATCHES` lists what was applied. If you get a *fixed* mock, the probe passes and nothing is patched.
* **How the mock routes prompts** (design constraint for every prompt in this project): it reads only the **first user message**, ignores system messages and history, and does *case-insensitive keyword matching on the whole message*. Order: `TICKET RECORD`/`pydantic`/`TicketRecord` → extraction; `POLICY ASSISTANT`/`retrieved`/`chunks` → RAG; `RETENTION BRIEF` → brief; `CLASSIFY`/`category` → classification. Consequences: label names live in the *system* message (if "Billing" appeared in the user message every ticket would classify as Billing); brief prompts avoid the words "retrieved" and "chunks" (they would route to RAG), so excerpts are called "Policy excerpts".

## 7. Part D-2 — `support_copilot.py` (run as a script) and `copilot.py`

### 7.1 Demonstrations (`demo_client`)
Each demo calls `mock_llm.reset()` first: 401 and 404 via `NEXT_STATUS_CODE`; truncation via `TRUNCATE_MODE=True`, `max_tokens=3`; no-memory (two requests vs one request containing history); rate limit via `REMAINING_429S=3` then 30 calls = 33 posts (check `len(mock_llm.CALL_LOG)`).

### 7.2 Tickets
* **Classification:** `ChatPromptTemplate` → `RunnableLambda(prompt_to_messages)` (converts `human/ai/system` to `user/assistant/system` dicts) → `RunnableLambda(call_llm)` → `StrOutputParser`. Three prompts (weak / strong zero-shot / few-shot), mock reset before each. Reference label = mapping from the ticket *subject* (my assumption; the brief's key was unavailable). Writes `ticket_classification.csv`.
* **Extraction:** `TicketRecord` fields `ticket_id?, subscriber_id? (TP+5 digits), category ∈ {Billing,Technical,Account,Recharge,General}, priority ∈ {Low,Medium,High}, issue_summary ≤80 chars, resolution, refund_due bool` — **reconstructed from the mock's output keys because the brief's exact schema was not available; replace it if you have the original.** System prompt = `PydanticOutputParser.get_format_instructions()`; human message = the raw ticket text, which starts with `TICKET RECORD` so the mock routes correctly. On failure: append the bad assistant reply + `VALIDATION ERROR: …`, up to 2 retries; `manual_review` after that; the batch never stops. A blank `ticket_id` is filled from the source row, a blank `issue_summary` from the ticket subject. Output: `ticket_extractions.jsonl`, 150 rows in order.

### 7.3 Retrieval and grounded answers
* **Chunking:** `chunk_text(text, size, overlap)` → windows of `size` characters, the next window starts `size − overlap` later, stop when a window reaches the end (no tail-only fragment). The brief's exact "start rule" was unavailable; this is my interpretation. With the generated policy files (336–437 chars) 400/60 gives **6** chunks (the brief expects 13, which implies longer policy files than this generator emits) and 200/30 gives 14.
* **Store:** `chromadb.Client()` (in memory), collection with cosine space, ids `policy_x.txt::i`, metadata `{source, chunk}`. Similarity = `1 − distance`. Top-3 retrieval.
* **Embeddings:** the default Chroma ONNX MiniLM model downloads ~80 MB on first use; that download failed/hung in the offline build environment, so the default is `HashEmbedding`: stop-word removal, light stemming, IDF (computed over the policy lines) weighted hashed unigrams + bigrams into 512 dims, L2-normalised; words absent from the policies have weight 0 and an all-OOV query maps to a reserved dimension (similarity ≈ 0). Set `EMBEDDING_BACKEND=onnx` to use MiniLM instead — then **re-derive the threshold**; all reported numbers are for the hash embedder.
* **Questions:** 16 in `QUESTIONS` (12 answerable with expected file + expected fact string, 4 unanswerable: France, cake, cricket, share price). The brief's list was unavailable.
* **Threshold:** midpoint between the lowest answerable and highest unanswerable top-1 similarity (0.180 at 400/60; gap only 0.018). Below it, `answer()` returns exactly `I don't have enough information to answer that.` and does not call the model. Otherwise the three chunks go into one user message beginning `POLICY ASSISTANT` (must be a user message — the mock ignores system messages). The ungrounded answer is the same question without excerpts.
* Outputs: `rag_eval.csv` (400/60, 16 rows), `rag_eval_chunk200.csv`, and `support_copilot_summary.json`.

### 7.4 `copilot.py` (retention briefs)
For each subscriber in `retention_priority.csv`: facts from SQLite (name, city, plan, tenure, failed/successful counts in the same 183-day window, asserted equal to the feature builder) → `features.build_features()` row → saved churn model `predict_proba` → **assert equal to the priority file to 4 dp** → band (High ≥0.40, Medium ≥0.20, else Low) → segment from `segments.csv` → retrieve 3 policy chunks → prompt starting `RETENTION BRIEF`, tenure and failed count cast to `int` → `RetentionBrief` (Pydantic) + consistency checks (subscriber id, band, real policy file, policy-rule offer) with up to 2 retries (`VALIDATION ERROR:` message). The mock's brief responder ignores its inputs (always band Low, probability 0.0, segment "Unknown", `subscriber_id` null), so every brief fails and is written by a deterministic fallback from the policy rules, marked `generated_by: "rule_fallback"` with the LLM errors kept in `llm_errors`. With a real LLM the same code path accepts the model output (`generated_by: "llm"`). Output `retention_briefs.jsonl` + `retention_briefs_summary.json`; the script asserts 15 rows and 15/15 policy-correct offers.

Policy rule: High & failed ≥3 → setup call + grace extension; else High & tenure ≥12 → 15% loyalty discount; else High → two-month free add-on; Medium/Low → no offer.

## 8. Full rebuild checklist (copy/paste)

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python generate_data.py            # expect the exact final line
python build_data.py               # Part A
python train_churn.py              # Part B   (~2.5 min)
python segment_and_spend.py        # Part C
python support_copilot.py          # Part D 1-3
python copilot.py                  # Part D 4
python -m pytest -q                # 20 pass + 2 xfail (the two documented gate failures)
git status --short                 # generate_data.py / mock_llm.py must show no modification
```

Verify afterwards:

| Check | Expected |
|---|---|
| `data/clean/subscribers.csv`, `recharges.csv` rows | 2,400 / 12,985 |
| `outputs/test_scores.csv` | 480 rows, columns `subscriber_id,churn_probability,churned` |
| `outputs/segments.csv`, `retention_priority.csv` | 2,400 / 15 rows |
| `outputs/ticket_extractions.jsonl` | 150 lines |
| `outputs/rag_eval.csv` | 16 rows; 4 `rejected=True` unanswerable |
| `outputs/retention_briefs.jsonl` | 15 lines, all offers match the rule |
| Mock call count in rate-limit demo | 33 |
| Total runtime | ~3 min |

Commit with `git add -A && git commit`; push to a single public `main` only when you decide to (not done here).

## 8b. Automated tests (`tests/`)

`python -m pytest -q` (from the repo root, after running the pipeline). Tests read the generated artifacts and never retrain, so they take ~3 s. Expected: **20 passed, 2 xfailed**.

| Area | What is checked |
|---|---|
| Hygiene | required files exist; `generate_data.py`/`mock_llm.py` have no git diff; README sections in the required order |
| Part A | 2,400 / 12,985 clean rows, unique IDs, 7 ages left missing (no imputation); SQL: 76 never-successful subscribers, TP00010 total 2,490 |
| Part B | split 1440/480/480 and churners 308/103/103; 45-combo/225-fit forest grid; leakage columns absent from features (12 numeric + 4 categorical); `test_scores.csv` schema/480 rows; reloaded model reproduces saved scores; cost ≤ 74,160 and recall ≥ 0.55 |
| Part C | segment/priority shapes, Premium and At-Risk present, priority sorted by risk and drawn from the test set; hand centroid distance == `predict` |
| Part D | 401/404 errors, 429 retry (33 posts, 3 recovered, 4th failure raises), truncation `finish_reason`; 150 classifications with valid labels; extraction keeps all 150 tickets in order, validates, coerces `"true"`, never raises on garbage (`manual_review`); chunking arithmetic; RAG 16 rows, 4 unanswerable get the exact fallback, no answerable rejected, top-3 hit always; briefs validate, band and offer follow the policy rule; policy rule table |
| Expected failures (`xfail`) | `test_f1_bar` (F1 ≥ 0.50) and `test_priority_churners_gate` (≥ 9 churners). If you improve the model and they start passing, pytest reports XPASS — then delete the `xfail` marks and update README/§0/§9. |

`tests/conftest.py` puts the repo root on `sys.path`. Tests that import `llm_client` also reset the shared mock state themselves. If you rebuild with different data or library versions, count-based assertions (e.g. 12,985 rows, 76 subscribers) are the first to flag the difference.

## 9. Known gaps, mismatches and why

| Gap | Cause | What to do |
|---|---|---|
| Recharge status 11,176/1,504/305 vs 11,442/1,422/121; revenue 7.30M vs 6.46M | the generator overwrites 500 random statuses after setting exact counts | none needed unless you have the original generator; compare yours with README |
| Chunks 6 vs 13 | generated policy files are short | none |
| Churn F1 0.460 < 0.50 | generator flips churn flags in ID order to hit exactly 514 churners, destroying most signal; the cost-optimal threshold (0.15) is very low | to try: AUC-oriented tuning/calibration, richer features; must still select on validation only |
| Only 4/15 priority churners | same weak churn model + noise spend target (R²≈0) | same |
| Leakage demo shows no inflation | leakage columns are random noise here | keep exclusion; note it in write-ups |
| Classification identical for all prompts, ~57% accuracy | mock ignores system prompts; subject and description are independent random draws | use a real model to see prompt effects |
| Extraction constant output, 0 refunds | mock passes empty subject/description to its record builder | same |
| Grounded fact coverage 1/12 | mock returns canned text chosen by prompt keywords | same |
| Briefs all `rule_fallback` | mock ignores inputs | same |
| Python 3.10 not 3.11/3.12; newer pins | what was available | fine; adjust pins if your Python differs |

## 10. Troubleshooting

* `UnboundLocalError: NEXT_STATUS_CODE` → `llm_client` was not imported before calling `mock_llm.post` directly. Always call through `llm_client`.
* Every ticket classified Billing → a label name leaked into the user message (see §6).
* Chroma "name must be 3–512 characters" → collection names need ≥3 chars.
* Chroma `EmbeddingFunction` errors on 1.x → the class needs `name()`, `get_config()`, `build_from_config()`.
* Embedding download hangs → stay on the default hash embedder; do not set `EMBEDDING_BACKEND=onnx` offline.
* `build_data.py` crashes in SQL step → a `;` inside a comment in `queries.sql`.
* Different model numbers on rerun → check library versions (RF results depend on scikit-learn/numpy versions) and that `generate_data.py` was not edited.
