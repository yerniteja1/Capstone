# Tata Play Subscriber Retention & Support Copilot

## Overview

Offline, synthetic-data learning project in four connected parts: **A** data audit/clean/SQLite, **B** churn model, **C** segments + spend + revenue-at-risk, **D** support copilot (LLM client, ticket classification/extraction, policy RAG, retention briefs). All LLM calls use the supplied `mock_llm.py`; no network, key or paid service is used.

All numbers below come from actual runs of the scripts (Python 3.10.12). Several do **not** match the reference values in `initialPlan.md`; each mismatch is called out where it occurs, with the cause. Step-by-step rebuild instructions and every design decision are in [notes.md](notes.md).

| Part | Status |
|---|---|
| A | Complete. Row/duplicate/rebuilt counts match; recharge status counts and revenue differ from the brief (generator behaviour). |
| B | Complete. Cost and recall bars met; **F1 bar (≥0.50) missed (0.460)**. |
| C | Complete. **Priority-list gate missed: 4 actual churners in the top 15 (needs ≥9).** |
| D | Complete. All files produced; the supplied mock forces workarounds (see Part D). |

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python generate_data.py        # -> generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
python build_data.py           # Part A (seconds)
python train_churn.py          # Part B (~2.5 min: 225-fit forest grid)
python segment_and_spend.py    # Part C
python support_copilot.py      # Part D: client demos, tickets, RAG
python copilot.py              # Part D: retention briefs
python -m pytest -q            # 20 passed, 2 xfailed (the two documented gate misses)
```

* Embedding backend: default is an offline, deterministic hashed-TF-IDF embedder (no download). `EMBEDDING_BACKEND=onnx python support_copilot.py` uses Chroma's MiniLM ONNX model instead (one-time ~80 MB download; not available in the build environment, so **not used for any reported number**).
* `generate_data.py` and `mock_llm.py` are unmodified. `llm_client.py` patches two bugs of `mock_llm.post` in memory (see Part D).
* Only `requests` is not exercised (live mode is optional and never called).

## Part A

Audit (raw → clean):

| Item | Value |
|---|---|
| Raw subscribers / exact duplicates | 2,415 / 15 → **2,400** clean |
| Raw recharges / exact duplicates | 13,055 / 60 |
| Unknown subscriber IDs removed | 10 → **12,985** clean rows |
| Unparsable amounts rebuilt (subscriber's monthly recharge) | 364 |
| City values normalised (7 canonical cities) | 1,824 |
| `auto_renew` values normalised (Yes/No) | 1,908 |
| Ages outside 10–100 set to missing | 7 (only 7 missing values remain; nothing imputed) |
| Status values lower-cased | 12,743 |
| Subscribers with no successful recharge | 76 ✔ |

| Recharge status (clean) | Actual | Brief reference |
|---|---|---|
| success | 11,176 | 11,442 |
| failed | 1,504 | 1,422 |
| pending | 305 | 121 |
| successful amount total (INR) | 7,298,916 | 6,457,573 |

**Mismatch cause:** the supplied generator builds exact status counts, then overwrites 500 random rows' status with a random choice of six variants (SUCCESS/success/FAILED/…), which shifts the totals. Rebuilt amounts are 364 as expected. I did not edit the generator or tune the cleaning to force the reference values.

SQL results (`sql/queries.sql`): revenue by plan — Standard 1,329,879; Premium 1,218,731; Movies 1,205,490; Family 1,189,840; Basic 1,182,601; Sports 1,172,373 (INR). 76 never-successful subscribers. City ranking Delhi 365, Bangalore 358, Chennai 352, Mumbai 343, Kolkata 333, Hyderabad 331, Pune 318 (no ties, so RANK = DENSE_RANK = ROW_NUMBER). TP00010: five successful recharges of INR 498, final running total **INR 2,490** ✔.

## Part B

| Item | Value |
|---|---|
| Features | 12 numeric + 4 categorical → **30** columns after one-hot |
| Split (seed 42, stratified) | 1,440 / 480 / 480; churners 308 / 103 / 103 ✔ |
| Leakage columns excluded | `closure_request_logged`, `next_cycle_recharge_inr` |
| Preprocessing | one `ColumnTransformer` in each Pipeline, fit on training rows only; 0 missing values after transform |
| Training statistics | e.g. median monthly_recharge 641, weekly hours 20.5, tenure 20 (all in `outputs/churn_summary.json`) |

Leakage experiment (RF, validation F1 at 0.5): valid 0.0185 vs with leakage columns 0.0189 — **no inflation**. In this generated data the two columns are independent noise (closure 0.202 vs 0.227 churn rate; correlation of next-cycle spend with churn −0.01), so the demonstration cannot show leakage here; they stay excluded by design.

Validation baselines (F1 / recall at 0.5): logistic 0.089 / 0.049; unrestricted tree 0.313 / 0.340; forest 0.034 / 0.019. Tree depth 1→10: train accuracy 0.786→0.883, validation F1 0.000→0.225 (depths 1–3 predict no churners).
CV (5-fold shuffled stratified, F1, train only): logistic 5 values, best C=1, F1 0.088; forest 45 combos = 225 fits, best (100 trees, depth None, split 2) F1 0.072.
Threshold (validation, cost = 1200×FN + 300×FP, 0.10–0.90): logistic 0.15 → INR 73,200; **forest 0.15 → INR 66,300 (selected)**.

Test, once, threshold 0.15: TN 152, FP 225, FN 5, TP 98; **cost INR 73,500** (no-action 123,600; offer-everyone 113,100); recall 0.951; precision 0.303; **F1 0.460**.

| Gate | Result |
|---|---|
| cost ≤ 74,160 | pass (73,500) |
| recall ≥ 0.55 | pass (0.951) |
| F1 ≥ 0.50 | **fail (0.460)** |

Cause: the generator forces exactly 514 churners by flipping rows in ID order after computing risk-driven labels, which erases most of the signal. Cost-optimal thresholds therefore sit very low (offer to most people). The saved model reloads with identical predictions (verified); `test_scores.csv` has 480 rows with `subscriber_id, churn_probability, churned`.
Top-5 forest importances: monthly_recharge_inr 0.091, max_recharge_amount 0.090, weekly_viewing_hours 0.089, total_recharge_amount 0.084, avg_recharge_amount 0.080 (flat — no dominant driver). Logistic coefficients: failed_recharge_count + (more failures → churn), monthly_recharge_inr − (higher spend → less churn), total_recharge_amount − .

## Part C

K sweep (tenure, weekly hours, monthly recharge standardised; `n_init=10`, seed 42):

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| inertia | 5388 | 4281 | 3455 | 2906 | 2419 | 2161 | 1968 |
| silhouette | 0.245 | 0.245 | **0.265** | 0.263 | 0.284 | 0.270 | 0.268 |

**K = 4** (best silhouette among 3/4/5; no sharp elbow — silhouettes are low everywhere because the data are uniform noise).

| Segment | Size | Tenure (mo) | Hours/wk | Recharge | Churn | Action |
|---|---|---|---|---|---|---|
| Established Heavy-Viewing | 586 | 29.2 | 29.2 | 510 | 18.4% | cross-sell upgrades/add-ons |
| Newer Heavy-Viewing | 651 | 12.2 | 28.7 | 763 | 21.4% | onboarding nudges |
| **At-Risk** | 562 | 14.4 | 10.9 | 474 | 26.7% | retention outreach, enable auto-renew |
| **Premium** | 601 | 27.5 | 12.0 | 821 | 19.5% | loyalty perks, early renewal reminders |

Hypothetical subscriber (4 mo, 15 h, INR 520): distances 2.689 / 1.799 / **1.069** / 2.593 → cluster 2 (At-Risk); `predict` agrees.
Correlations (tenure, hours, monthly recharge, plan price): only pair above 0.9 is monthly_recharge vs plan_price (r = 0.967); all others |r| ≤ 0.02.

Spend model (1,886 non-churned; 1,508/378 split; seven features: tenure, hours, monthly recharge, plan price, successful count, failed count, auto-renew): the target `next_cycle_recharge_inr` is uniform noise, so every model has R² ≈ 0.

| Model | CV R² | Test R² | MAE | RMSE |
|---|---|---|---|---|
| Linear | −0.010 | −0.021 | 309.7 | 353.3 |
| Ridge (α=1000) | −0.006 | −0.017 | 308.9 | 352.6 |
| Lasso (α=30) | −0.003 | −0.016 | 308.4 | 352.5 |

Lasso zeroes **all seven** coefficients (predicts the mean). Stability over 5 subsamples (mean coefficient SD): linear 5.78, Ridge α=30 4.14 — Ridge is more stable, mostly for the collinear recharge/plan-price pair (SD 14.6→9.0 and 11.8→6.3).
Priority (Ridge pipeline × churn probability on the 480 test subscribers; top 15): total expected risk **INR 5,054**; **4 of 15 actually churned** (needs ≥9 → **gate failed**; a 27% hit rate against a 21% base rate is little lift). These are already-known test outcomes, not a forecast.

## Part D

**Client** (`llm_client.py`): 401 → `LLMAuthError`, 404 → `LLMNotFound`; `max_tokens=3` → text "Bil", `finish_reason="length"`; the mock has no memory (history in one request gets the same generic reply); 3 rate limits recovered with delays 0.05·2ⁿ then 30 successful calls = **33 posts** ✔.
**Mock defects:** `mock_llm.post` raises `UnboundLocalError` on every call (missing `global`), and calls `_classification_response` with 3 arguments (accepts 2). `llm_client.py` fixes both in memory; the file is untouched.

**Classification** (150 tickets): weak, zero-shot and few-shot prompts all return 150 valid labels and are **identical** (accuracy 57.3% against a subject-derived reference, 64 mismatches) because the mock ignores the system prompt; the 3 injected rate limits were recovered in the first run. Chain-of-thought is unnecessary: it is a single-label keyword task. The reference label is my own subject→label mapping (the brief's answer key was not available), and subject/description in the generated tickets are independent random draws, so ~57% is the ceiling for a keyword matcher.

**Extraction** (`TicketRecord`, Pydantic v2; reconstructed schema, see notes): all **150 rows `ok`**, 0 retried, 0 `manual_review`, 0 first-failure types, **0 refunds** and 0 missing subscriber IDs. The mock returns a constant record (category General, priority Medium, empty summary, refund false), so the empty summary is filled from the ticket subject. Coercion (`"true"`→True) and two validation failures (`literal_error`, `value_error`) are demonstrated; a scripted LLM recovers on attempt 3, and always-bad output ends as `manual_review`.

**Retrieval** (in-memory Chroma, cosine, hashed-TF-IDF embeddings; 16 questions = 12 answerable + 4 unanswerable written by me):

| | 400 / 60 | 200 / 30 |
|---|---|---|
| chunks | 6 (reference: 13) | 14 |
| top-1 / top-3 file accuracy | 1.00 / 1.00 | 1.00 / 1.00 |
| keyword baseline | 1.00 | 1.00 |
| answerable top-1 similarity | 0.189–0.529 | 0.266–0.524 |
| unanswerable top-1 similarity | 0.000–0.172 | 0.000–0.242 |
| threshold (midpoint) | 0.180 | 0.254 |
| gap between ranges | **0.018** | 0.024 |
| unanswerable rejected with exact fallback | 4/4 | 4/4 |
| answerable wrongly rejected | 0 | 0 |
| fact in top-3 | 12/12 | 12/12 |
| fact in grounded answer | 1/12 | 2/12 |

The margin is very narrow, so the threshold is fragile (off-topic "cricket" scores 0.172). The generated policy files are only 336–437 characters, so a 400-character window is nearly one chunk per file; halving the window did not hurt retrieval here, but chunk boundaries can cut a rule from its qualifier (e.g. "…more than 4 hours" from "qualify for a credit"). Grounded answers rarely contain the fact because the mock's RAG responder keyword-routes on the whole prompt and returns canned text, not an extraction from the excerpts. Grounded vs ungrounded answers are both saved in `outputs/rag_eval.csv`.

**Retention briefs** (15): all validate, subscribers/bands match, offers obey the policy rule (15/15), source `policy_retention.txt`. Every score matched the priority file to 4 dp. Bands: 15 High, 0 Medium/Low. Actions: 12 two-month free add-on, 3 15% loyalty discount, 0 setup-call (nobody has ≥3 failed recharges in the window).
**Important:** the mock's brief responder ignores its input (probability 0.0, band Low, segment "Unknown", `subscriber_id: null`), so **all 15 failed the consistency checks after 3 attempts and the written briefs are `generated_by: "rule_fallback"`** (deterministic policy rules, same schema). The LLM path is implemented and tested, but did not produce any final brief.

| Rule (policy_retention.txt) | Offer |
|---|---|
| High and ≥3 failed recharges | setup call + grace extension |
| High and tenure ≥12 months | 15% loyalty discount |
| other High | two-month free add-on |
| Medium / Low | no offer |

## Limitations and Next Steps

1. **Synthetic data, one window.** One observation date (2026-03-31) and one label window; the generator's forced 514-churner step weakens the signal (best F1 0.46) and the leakage columns are pure noise.
2. **Deterministic, defective mock LLM.** Prompts barely influence output, the brief responder ignores inputs, and two bugs need in-memory patches; classification/extraction/RAG quality numbers say little about a real model.
3. **Revenue-at-risk list uses known test outcomes** and the spend target is noise (R² ≈ 0), so the ranking is essentially churn probability × a near-constant; the ≥9-churner gate is not met.
4. **Narrow retrieval margin** (0.018) on 16 self-written questions and tiny policy files; hashed embeddings are not semantic.
5. Reference counts for Part A status totals, chunk count (6 vs 13) and several gates do not match the brief; no number was hard-coded to hide that.

Next steps: time-based validation on real operational data (with approval); calibrate and monitor the threshold; human review of every retention offer; evaluate retrieval on a broad, independently written question set with a real embedding model; replace the mock with a real model behind `llm_client.py` (`LLM_MODE=live`).
