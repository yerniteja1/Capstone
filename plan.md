# Tata Play Subscriber Retention & Support Copilot

## Build plan

This plan turns the capstone brief into a small, reproducible Python project. Build one layer at a time and save each layer's output before starting the next. The supplied data and language model are synthetic/offline; this is a learning project, not a production Tata Play system.

## 1. What to build

Deliver one public GitHub repository on `main` containing a reproducible pipeline with four connected parts:

1. **Data foundation:** audit the generated CSV exports, clean them without filling missing values, save clean CSVs, load SQLite and run four analytical SQL queries.
2. **Churn model:** build leakage-safe features, compare and tune classifiers, choose an action threshold using explicit business costs, evaluate once on a held-out test set, and save the selected model and scores.
3. **Segments and revenue risk:** profile subscriber groups, build a next-cycle spend model, and rank the test subscribers by expected revenue at risk.
4. **Support copilot:** classify tickets, validate structured ticket extraction, retrieve answers from policy files, and produce policy-grounded retention briefs for the top 15 subscribers.

The project is successful when every stage can be run in order from a clean clone, the generated outputs are committed, the README reports the required findings, and downstream stages consume upstream artifacts rather than duplicating logic.

## 2. Keep the implementation simple

- Use Python 3.11 or 3.12, pandas, numpy, scikit-learn, SQLite, joblib, Pydantic v2, LangChain Core and ChromaDB. Use the supplied `mock_llm.py` for all model calls; no API key or paid service is needed.
- Keep scripts small and single-purpose. Put shared feature construction in `features.py`; have both model scoring and the retention copilot import it.
- Use deterministic seeds wherever data is split, sampled, clustered or modeled. Use the fixed observation date `2026-03-31` for recharge features.
- Keep model preprocessing inside scikit-learn Pipelines. Fit imputers, scalers and encoders on training data only. Never train on `closure_request_logged` or `next_cycle_recharge_inr` for churn: both are known only during/after the outcome window.
- Keep raw data immutable. Clean into `data/clean/`; write derived results under `outputs/`.
- Do not add a web app, dashboard, charts, images or external service. The required deliverable is code, text, CSV/JSONL outputs and SQLite.
- Do not modify the supplied `generate_data.py` or `mock_llm.py`.

## 3. Repository layout

Use this layout (extra helper modules are fine):

```text
.
├── generate_data.py                 # supplied, unchanged
├── mock_llm.py                      # supplied, unchanged
├── requirements.txt
├── .gitignore
├── README.md
├── initialPlan.md
├── features.py                      # shared point-in-time churn features
├── build_data.py                    # audit, clean, SQLite load and SQL results
├── sql/queries.sql
├── train_churn.py                   # leakage experiment, model selection, scoring
├── segment_and_spend.py             # clusters, profiles, spend models, priority
├── llm_client.py                    # retries, status handling, optional live switch
├── support_copilot.py               # classification, extraction, retrieval
├── copilot.py                       # per-subscriber retention briefs
├── data/
│   ├── raw/                          # generated inputs
│   ├── clean/                        # Part A outputs
│   ├── policies/                     # generated policy text inputs
│   └── tataplay.db                   # Part A SQLite database
└── outputs/                          # committed outputs from Parts B–D
```

Required committed outputs:

| Part | Paths |
|---|---|
| A | `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D | `outputs/ticket_classification.csv`, `outputs/ticket_extractions.jsonl`, `outputs/rag_eval.csv`, `outputs/retention_briefs.jsonl` |

## 4. Fourteen-day sequence

Treat this as a suggested schedule. Do not move on until the checkpoint for the current part is met.

| Days | Focus | Done when |
|---|---|---|
| 1 | Environment, supplied files, data generation, repository skeleton | The generator's final line is `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`; required files and ignore rules are in place. |
| 2–3 | Part A audit, cleaning, SQLite and SQL | Clean files/database exist; all four SQL query results and audit/cleaning counts match the references in the brief. |
| 4 | Churn features, target framing, split and leakage demonstration | 2,400-row feature table is built; 1,440/480/480 stratified train/validation/test sets are fixed; the two leakage columns are excluded from valid models. |
| 5 | Preprocessing, baselines and tree-depth experiment | One training-fitted preprocessor is reused in pipelines; validation baseline and model comparison are recorded. |
| 6 | Cross-validation, cost threshold, final test evaluation | Both model grids run on training only; threshold is selected on validation only; selected model clears all three test bars. |
| 7 | Feature explanations and saved churn artifacts | Model reload gives identical test predictions; 480-row score file has required columns. |
| 8 | Clustering and segment naming | K=2–8 table, chosen K, interpretable segment profiles and manual centroid check are documented. |
| 9 | Spend regression and revenue-at-risk list | Ridge/Lasso/linear results and stability comparison are documented; top-15 priority file has at least 9 actual churners. |
| 10 | Offline LLM client and prompt classification | Error/retry behavior and all three classifier prompt results match expected behavior. |
| 11 | Pydantic ticket extraction | All 150 tickets produce a JSONL row; retries recover where possible and remaining cases are `manual_review`. |
| 12–13 | Policy chunking, retrieval evaluation and grounded answering | Both chunk-size evaluations, threshold behavior and grounded/un-grounded comparisons are recorded. |
| 14 | Retention briefs, README, clean-clone reproduction | All 15 briefs validate and follow the policy rule; README and committed outputs reproduce from start to finish. |

## 5. Part A — data foundation

### Build steps

1. Create and activate a virtual environment. Install the allowed dependencies and save pinned versions in `requirements.txt`. Add `.env`, the virtual environment and `__pycache__/` to `.gitignore`.
2. Copy the two supplied scripts exactly and run `python generate_data.py` once. Raw CSVs and policy files are generated under `data/raw/` and `data/policies/`.
3. In `build_data.py`, audit `subscribers.csv` and `recharges.csv`: report shapes, dtypes and missing count/percentage per column, plus duplicate, invalid, spelling and orphan counts.
4. Clean subscribers: remove exact duplicate rows; normalize the seven city names and `auto_renew`; set age outside 10–100 to missing. Keep other missing fields missing.
5. Clean recharges: remove exact duplicates and unknown subscriber IDs; lowercase status; parse recharge dates; convert amount to numeric, replacing unparsable amounts with that subscriber's monthly recharge. Save the three clean CSVs; copy plans unchanged.
6. Load the clean tables into `data/tataplay.db`. Put four readable queries in `sql/queries.sql` and execute them from Python: revenue by plan, never-successful subscribers, city ranking with `RANK`/`DENSE_RANK`/`ROW_NUMBER`, and TP00010's running total.
7. Record each cleaning rule and the number of rows/values it changed. State clearly that Part A does not impute missing values.

### Part A checkpoint numbers

Use the brief's exact references to check the run. Core checks include: 2,415 raw subscribers with 15 duplicates; 13,055 raw recharges with 60 duplicates; 2,400 clean subscribers; 12,985 clean recharge rows; 364 rebuilt amounts; 11,442 successful, 1,422 failed and 121 pending recharge rows; successful amount total INR 6,457,573. Query checks include 76 subscribers with no successful recharge, and five successful recharges for TP00010 with final running total INR 2,490. The full reference query outputs are included in the project brief; copy the actual run results into README tables.

## 6. Part B — churn prediction

### Build steps

1. Create `features.py` to join clean subscriber rows with six-month recharge aggregates through `2026-03-31`: successful count, failed count and days since last successful recharge. No-recharge counts are zero; missing recency remains missing.
2. Define the twelve numeric and four categorical features in the brief. Keep `churned` as the label. Explicitly exclude `closure_request_logged` and `next_cycle_recharge_inr` from every production feature set.
3. Split stratified in this order with seed 42: hold out 20% test, then hold out 25% of the remainder for validation. Use training for fitting/CV, validation for comparison and threshold choice, and test once at the end.
4. Demonstrate leakage by comparing the specified random forest with and without the two unavailable-at-prediction features. Keep the leaky experiment separate from all valid model artifacts.
5. Build one `ColumnTransformer`: median imputation and scaling for numeric fields; most-frequent imputation and one-hot encoding for categoricals. Fit only on training rows. Confirm transformed data contain no missing values.
6. Report validation baseline, logistic regression, unrestricted tree and forest. Sweep tree depth 1–10 and show train accuracy beside validation churn F1.
7. Tune logistic regression over the specified five `C` values and random forest over the specified 45 combinations. Use 5-fold shuffled stratified CV, seed 42 and F1 scoring, on training only. Report means, standard deviations and best parameters.
8. On validation, test thresholds from 0.10 to 0.90 in 0.05 steps. Minimize `1200 × missed churners + 300 × needless offers`. Select the final model based on validation cost and interpretability. Only then evaluate that threshold on test and compare with no-action/everyone-offered policies.
9. Explain top five forest importances and at least three logistic coefficient signs. Save/reload the selected pipeline and verify exact test prediction equality. Save the test probabilities and labels to `outputs/test_scores.csv`.

### Part B acceptance gate

The split must be 1,440/480/480 with 308/103/103 churners. No preprocessing fit or threshold selection may see test data. The selected model must achieve test cost at most INR 74,160, recall at least 0.55 and F1 at least 0.50. `test_scores.csv` must contain 480 rows and `subscriber_id`, `churn_probability`, `churned` columns. Report feature count, imputer/scaler training statistics, validation results, CV grid size (45 combinations / 225 fits for the forest), chosen thresholds and test confusion counts/cost in README.

## 7. Part C — segments, spend and revenue at risk

### Build steps

1. Standardize tenure, weekly hours and monthly recharge for all 2,400 subscribers. Fit KMeans for K=2…8 (`n_init=10`, seed 42); record inertia and silhouette. Choose K from 3, 4 or 5 using elbow, silhouette and useful business interpretation.
2. Profile each cluster by size, mean tenure, mean hours, mean monthly recharge and churn rate. Name clusters and recommend one action each. Mark the highest-recharge group Premium and highest-churn group At-Risk. Cluster IDs are arbitrary labels.
3. For a hypothetical subscriber (4 months, 15 hours/week, INR 520), calculate distances to scaled centroids by hand and confirm the closest cluster matches `kmeans.predict`.
4. Save one segment assignment per subscriber to `outputs/segments.csv`.
5. Show the four viewing-variable correlations and list every pair whose absolute correlation exceeds 0.9.
6. On non-churned subscribers only, predict next-cycle recharge from the seven specified behavioral/plan features. Use a seeded 80/20 split, standardized Linear Regression, Ridge and Lasso. Tune Ridge/Lasso alpha over the specified ten values with 5-fold CV and R² scoring. Report CV R² and test R²/MAE/RMSE, Lasso zero coefficients, and the five-subsample coefficient stability comparison (Linear Regression vs Ridge alpha=30).
7. Apply the best Ridge spend pipeline to the 480 Part B test subscribers, calculate churn probability × predicted next recharge, and save the top 15 rows to `outputs/retention_priority.csv`. Report their total risk and number who churned. Note that their outcomes are already known because these are test-set examples.

### Part C acceptance gate

The segment file has 2,400 rows and the priority file has 15 rows with the required columns. The hand distance calculation agrees with `predict`; at least 9 priority subscribers actually churned. README includes the K table, profiles, correlation findings, regression metrics, stability comparison and priority summary.

## 8. Part D — support copilot

### A. Offline client

Implement `call_llm(messages, temperature=0.0, max_tokens=300)` in `llm_client.py`. Default to `mock_llm.post`; build the bearer/content-type headers and expected payload. Return text only for HTTP 200; raise clear errors for 400/401/404; retry 429 at most three times with delays `0.05 × 2**n`; record/handle `finish_reason="length"`. Add an optional `LLM_MODE=live` switch using `requests` and a key from an environment variable, but do not make live calls or store a key. Include docstrings.

Demonstrate reset-isolated 401 and 404 responses, truncation at `max_tokens=3`, no-memory vs same-request conversation behavior, and 30 successful simple calls after exactly 3 recovered rate limits (33 posts total).

### B. Ticket classification and extraction

Build classification with `ChatPromptTemplate`, a plain function that converts prompt values to messages, `call_llm`, and `StrOutputParser`. Run readable tickets under weak, strong zero-shot and few-shot prompts, resetting the mock each time. Save zero-shot/few-shot labels in `outputs/ticket_classification.csv`; document valid-label count, accuracy, recovered rate limits, the four residual errors and why chain-of-thought is unnecessary here.

For extraction, define the exact `TicketRecord` Pydantic schema in the brief. Show coercion and two validation failures. Use `PydanticOutputParser` instructions in the system prompt and the raw ticket as the entire human message. Retry parser failures up to twice by appending the bad assistant output and a `VALIDATION ERROR:` user message. Never stop the batch on a bad ticket: save `manual_review` when retries fail. Write all 150 tickets in order to `outputs/ticket_extractions.jsonl` and report statuses, first-failure types, refund count and missing subscriber IDs.

### C. Policy retrieval and grounded answers

Implement character chunking with size 400/overlap 60 and the specified start rule. Store 13 chunks in an in-memory Chroma collection using cosine distance and a documented embedding option (Sentence Transformers or Chroma ONNX). Each chunk has a unique ID and `{source, chunk}` metadata. Implement top-3 retrieval with similarity `1 - distance`.

Evaluate the 16 policy questions. Compare top-3/top-1 file accuracy and a deterministic keyword baseline; report similarity ranges separately for answerable and unanswerable questions. Choose a rejection threshold from the observed gap. Below threshold, return exactly `I don't have enough information to answer that.` without calling the model. Otherwise provide only the three retrieved chunks with the required `POLICY ASSISTANT` prompt. Save grounded and ungrounded answers plus retrieval fields to `outputs/rag_eval.csv`.

Repeat with size 200/overlap 30 and report chunk count, relevant-fact top-3 coverage and grounded fact coverage. Explain why chunk boundaries can remove needed context. Do not hide borderline threshold results if the embedding build moves them.

### D. Retention briefs

Implement `build_brief(subscriber_id)` in `copilot.py` for each of the top 15. Read subscriber/recharge facts from SQLite; use the shared Part B feature function and re-score with the saved churn model. Assert the score matches the priority file to four decimals. Determine risk band (High ≥0.40, Medium ≥0.20, otherwise Low), read the segment, retrieve three policy chunks, then ask for one JSON object under the required `RETENTION BRIEF` system prompt.

Validate with Pydantic and retry invalid output. Check the returned subscriber and risk band match inputs and the policy source is a real policy file. Cast tenure and failed count to integers in the prompt. Save one JSONL row per subscriber in `outputs/retention_briefs.jsonl`. Verify the offers: High with at least 3 failed recharges gets setup call and grace extension; otherwise High with tenure ≥12 gets 15% loyalty discount; other High gets a two-month free add-on; Medium/Low gets no offer. Report valid count, bands and actions.

### Part D acceptance gate

All output files exist; extraction never crashes on malformed output; grounded answers use retrieved context and the four unanswerable questions receive the exact fallback; all 15 briefs validate, pass consistency checks and obey the policy rule. README includes every requested prompt/retry/classification/extraction/retrieval/brief metric.

## 9. README and reproducibility

README must have these top-level sections, in this order: `Overview`, `Reproduce`, `Part A`, `Part B`, `Part C`, `Part D`, `Limitations and Next Steps`. Put every requested number in the matching section as a compact table or short list. Include assumptions and material deviations from reference values.

The `Reproduce` section should give numbered shell commands from environment creation through the final script, for example:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py
python build_data.py
python train_churn.py
python segment_and_spend.py
python support_copilot.py
python copilot.py
```

Keep generation deterministic and each script safe to rerun. Pin dependencies where reference reproducibility matters. Document the embedding backend and its one-time download. Add at least four honest limitations: synthetic data, one observation/label window, deterministic mock LLM, priority list derived from known test outcomes, and/or the narrow retrieval rejection margin. Suggest practical next steps such as time-based validation, real operational data with approval, human review, threshold monitoring and retrieval evaluation on broader policy questions.

## 10. AI-assisted build playbook (OpenRouter free models)

Use this section when asking a coding model to implement the project in the shared repository. Free model availability, context limits and quality vary, so give the model one phase at a time, keep the work in files, and check the phase gate before moving on. Do not ask a model to generate the entire repository in one response.

### Operating rules for the coding model

Paste these rules into the start of each new model session, then include the specific phase request below.

```text
You are implementing the Tata Play Subscriber Retention & Support Copilot in this existing repository.

Rules:
1. Read initialPlan.md and inspect the current repository before editing. Treat the supplied generate_data.py and mock_llm.py as immutable inputs. Do not invent their contents.
2. Work only on the phase requested. Preserve working files from earlier phases. Do not replace a working implementation with a broad rewrite.
3. Make actual changes to repository files; do not answer with code blocks alone. Keep modules small, deterministic, and runnable from the repository root.
4. Before finishing, inspect the changed files and run only the checks requested for this phase. Do not claim a check passed unless you ran it and saw the result. If a dependency, data file, or required context is missing, identify it and complete independent work that remains possible.
5. Do not use network calls or paid APIs in the project. Part D must call the supplied mock_llm.py. Do not put secrets in files. Do not modify the two supplied scripts.
6. Respect the project's data split boundaries. Never fit preprocessing, tune a threshold, or select a model using test rows. Never use churn leakage fields as valid churn predictors.
7. Keep results and explanations reproducible. Use the specified seeds, dates, paths, schemas, retry limits, prompts and thresholds. When a reference differs, report the actual result and likely reason instead of hard-coding a reference number.
8. End with a short handoff: files changed, commands run and results, remaining tasks, and the exact next phase to request. Do not mark incomplete work complete.
```

### Recommended model workflow

1. **Use a strong free coding model for architecture and debugging; use a faster free model for small isolated edits.** Model availability changes, so select a currently available free coding model in OpenRouter rather than pinning this plan to a model name.
2. **Keep one canonical repository.** Have the model edit the current workspace or provide a patch you apply there. Do not let separate sessions independently rewrite the same files.
3. **Give each phase the relevant files and a narrow outcome.** If the model forgets earlier decisions, point it to `initialPlan.md`, the README and the current source files instead of pasting a long chat history.
4. **Make every phase leave a runnable checkpoint.** Commit or otherwise save a known-good checkpoint before asking for the next phase. Ask the model to explain errors and fix them before proceeding.
5. **Reserve the final phase for a clean reproduction.** The model should run the README commands in order, fix real failures, and update documentation from actual outputs.

### Phase prompts

Copy the shared operating rules above, then send one prompt at a time.

#### Phase 0 — inspect and make an implementation map

```text
Inspect the repository and initialPlan.md. Do not implement the project yet. Identify which required files already exist, whether generate_data.py and mock_llm.py are present and unchanged, and which inputs/outputs are missing. Return a concise dependency map and a numbered implementation sequence that follows the plan. Do not ask me questions for choices already determined by the plan. If a required supplied file is absent, state that blocker clearly and continue mapping independent work.
```

**Gate:** the model has correctly understood the inputs, artifact paths, dependency order A → B → C → D and the test-set boundary.

#### Phase 1 — scaffold and data foundation

```text
Implement Part A only. Create the minimal project scaffold, requirements.txt, .gitignore, build_data.py and sql/queries.sql. Preserve supplied scripts. Generate data only if the supplied generator exists. In build_data.py, audit raw subscribers/recharges, clean according to Part A in initialPlan.md, save the three clean CSVs, load the SQLite tables and execute the four SQL queries. Keep missing values unfilled. Make the script safe to rerun. Run it and compare output counts/results to the Part A checkpoints. Do not begin modeling. Add a concise Part A section to README.md with actual measured results and any mismatches.
```

**Gate:** clean CSVs and database exist; all four queries execute; audit/cleaning results are recorded; missing values were not imputed.

#### Phase 2 — point-in-time features and churn evaluation

```text
Implement Part B only, using Part A outputs. First create features.py with one shared point-in-time feature builder for recharge aggregates through 2026-03-31. Then create train_churn.py with the specified stratified train/validation/test split, isolated leakage experiment, training-fitted ColumnTransformer pipelines, baseline/tree experiments, both exact CV grids, validation cost threshold selection and one final test evaluation. Exclude closure_request_logged and next_cycle_recharge_inr from all valid churn models. Save outputs/churn_model.joblib and outputs/test_scores.csv. Add actual results and the required split/preprocessing safeguards to README Part B. Run the script and verify the acceptance bars before reporting completion.
```

**Gate:** correct split sizes; no test leakage; model meets cost/recall/F1 bars; saved model reload reproduces predictions; score CSV has 480 rows and exact columns.

#### Phase 3 — clustering, spend model and priority list

```text
Implement Part C only, consuming the clean Part A data and Part B test scores. Create segment_and_spend.py. Compute K=2..8 clustering metrics, choose and profile K, check the hypothetical assignment by explicit centroid distances, compute the requested correlation and regression/stability results, then write outputs/segments.csv and outputs/retention_priority.csv. Use the specified seeds, splits and feature sets. Report actual results in README Part C, including that the priority list contains test-set outcomes already known. Run the script and check its row counts and minimum churn count.
```

**Gate:** all requested Part C metrics are documented; segment file has 2,400 rows; priority file has 15 rows and at least 9 churners; manual centroid calculation matches `predict`.

#### Phase 4 — LLM client, classification and extraction

```text
Implement the first half of Part D only: llm_client.py plus ticket classification and validated extraction in support_copilot.py. Use mock_llm.py for every model call. Implement the exact retry/error behavior, prompt formats and Pydantic schemas from initialPlan.md. Save outputs/ticket_classification.csv and outputs/ticket_extractions.jsonl. Ensure a malformed ticket never crashes the batch and unresolved records become manual_review. Run the demonstrations and all 150-ticket processing. Add actual results to README Part D. Do not implement Chroma retrieval or retention briefs in this phase.
```

**Gate:** client demonstrations pass; classification has expected label quality; extraction yields a row for each of 150 tickets and records failures without aborting.

#### Phase 5 — policy retrieval and grounded answering

```text
Implement policy chunking, Chroma storage, retrieval evaluation, grounded answering and the small-chunk comparison from Part D in support_copilot.py. Use in-memory Chroma, cosine distance and one documented supported embedding option. Use the exact rejection fallback and prompt shape in initialPlan.md. Run all 16 questions, save outputs/rag_eval.csv, and report actual answerable/unanswerable similarities, accuracy, keyword baseline and chunk-size findings. Keep the offline mock; do not use a hosted model.
```

**Gate:** retrieval evaluation is reproducible; all four unanswerable questions use the exact fallback; grounded answers are checked against expected facts; threshold margin and any deviations are honestly reported.

#### Phase 6 — retention briefs

```text
Implement copilot.py and the final Part D retention workflow. For the 15 priority subscribers, query SQLite, call the shared Part B feature builder, rescore with the saved model and assert agreement to four decimals. Read segment assignments, retrieve policy chunks, generate one JSON response through mock_llm, validate/retry it and enforce the subscriber/risk-band/source consistency rules and offer policy. Write outputs/retention_briefs.jsonl. Run the workflow, report valid briefs and actual risk/action counts, and add the policy rule table to README Part D.
```

**Gate:** 15 JSONL records; all valid and consistent; every offer matches the policy conditions; every source names a real policy file.

#### Phase 7 — README, reproduction and final audit

```text
Audit the entire repository against initialPlan.md. Do not add new product scope. Run every command in the README Reproduce section, in order, from a clean generated-data state (do not delete user files; identify the exact generated artifacts you will refresh first). Fix reproducibility issues. Confirm all required output paths, columns and row counts. Check that the README has the exact required top-level sections in order and that every reported number comes from actual output. Check git diff for accidental edits to generate_data.py or mock_llm.py and for secrets. Update README with actual commands, dependency/embedding notes, all results and at least four limitations. Finish with a checklist showing pass/fail and any remaining blockers; do not claim a public GitHub push unless it actually happened.
```

**Gate:** a clean run succeeds end-to-end, files and README match the project requirements, and no supplied file or secret was altered/added.

### When a model gets stuck

- Ask it to inspect the exact traceback and the relevant function, then make the smallest targeted fix. Avoid asking it to regenerate a whole module to fix one error.
- For reference mismatches, request a small diagnostic table (counts, dtypes, split membership, threshold costs, prompt messages) before changing logic.
- If a free model hits its context limit, start a fresh session with the shared operating rules, `initialPlan.md`, current README, relevant source files and the last handoff. Do not make it infer unseen code.
- If model output is truncated, ask for one file or one patch at a time. Require the model to reread the saved file after editing.
- If a dependency install or embedding download fails, distinguish environment/network failure from code failure. Record the actual embedding backend and result; do not silently substitute a hosted model.

## 11. Final checklist

- [ ] Supplied scripts are unchanged; generated data matches the expected final line.
- [ ] `requirements.txt`, `.gitignore`, all source files and all required outputs are present.
- [ ] The exact README section order and all requested findings are present.
- [ ] Every script runs from a clean clone in README order with fixed seeds.
- [ ] Part B preprocessing and threshold selection never use test rows; only final evaluation does.
- [ ] Saved model reload, subscriber rescoring and retention brief consistency checks pass.
- [ ] All artifacts are committed on the single `main` branch; submit only that repository link.
- [ ] No additional hosted links, screenshots, PDFs, presentations or charts are included.
