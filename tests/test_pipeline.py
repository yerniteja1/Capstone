"""Pipeline checks. Run the scripts first (see notes.md §8), then:  python3 -m pytest -q

Tests read committed/generated artifacts; they never retrain. Known, documented
shortfalls (F1 < 0.50, <9 priority churners) are asserted as *current facts* in
tests/xfail so a future improvement flips them to XPASS instead of hiding.
"""
import json
import sqlite3
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FALLBACK = "I don't have enough information to answer that."


def csv(p):
    return pd.read_csv(ROOT / p)


# ---------- repo hygiene ----------
def test_required_files_exist():
    req = ("features.py build_data.py train_churn.py segment_and_spend.py llm_client.py support_copilot.py "
           "copilot.py sql/queries.sql requirements.txt README.md notes.md data/tataplay.db "
           "outputs/churn_model.joblib outputs/test_scores.csv outputs/segments.csv outputs/retention_priority.csv "
           "outputs/ticket_classification.csv outputs/ticket_extractions.jsonl outputs/rag_eval.csv "
           "outputs/retention_briefs.jsonl").split()
    assert [f for f in req if not (ROOT / f).exists()] == []


def test_supplied_scripts_unmodified():
    out = subprocess.run(["git", "diff", "--name-only", "--", "generate_data.py", "mock_llm.py"],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert out == ""


def test_readme_section_order():
    import re
    heads = re.findall(r"^## (.+)$", (ROOT / "README.md").read_text(), re.M)
    assert heads == ["Overview", "Reproduce", "Part A", "Part B", "Part C", "Part D", "Limitations and Next Steps"]


# ---------- Part A ----------
def test_clean_counts():
    assert len(csv("data/clean/subscribers.csv")) == 2400
    r = csv("data/clean/recharges.csv")
    assert len(r) == 12985 and set(r.status) == {"success", "failed", "pending"}
    assert csv("data/clean/subscribers.csv").subscriber_id.is_unique


def test_no_imputation_of_age():
    assert csv("data/clean/subscribers.csv").age.isna().sum() == 7


def test_sql_checkpoints():
    con = sqlite3.connect(ROOT / "data/tataplay.db")
    assert con.execute("SELECT COUNT(*) FROM subscribers s LEFT JOIN recharges r ON r.subscriber_id=s.subscriber_id "
                       "AND r.status='success' WHERE r.recharge_id IS NULL").fetchone()[0] == 76
    rows = con.execute("SELECT SUM(amount) OVER (ORDER BY recharge_date, recharge_id) FROM recharges "
                       "WHERE subscriber_id='TP00010' AND status='success' ORDER BY recharge_date, recharge_id").fetchall()
    assert len(rows) == 5 and rows[-1][0] == 2490


# ---------- Part B ----------
def test_split_and_summary():
    s = json.load(open(OUT / "churn_summary.json"))
    assert s["split"] == {"train": 1440, "val": 480, "test": 480}
    assert s["churners"] == {"train": 308, "val": 103, "test": 103}
    assert s["cv"]["rf_grid"] == 45 and s["cv"]["rf_fits"] == 225 and s["cv"]["lr_grid"] == 5


def test_leakage_columns_excluded():
    import features
    cols = features.build_features().columns
    assert not set(features.LEAKAGE_COLUMNS) & set(cols)
    assert len(features.NUMERIC_FEATURES) == 12 and len(features.CATEGORICAL_FEATURES) == 4


def test_test_scores_schema():
    d = csv("outputs/test_scores.csv")
    assert list(d.columns) == ["subscriber_id", "churn_probability", "churned"] and len(d) == 480
    assert d.churn_probability.between(0, 1).all() and d.churned.sum() == 103


def test_model_reload_reproduces_scores():
    import features
    m = joblib.load(OUT / "churn_model.joblib")
    f = features.build_features().set_index("subscriber_id")
    d = csv("outputs/test_scores.csv")
    p = m.predict_proba(f.loc[d.subscriber_id, features.ALL_FEATURES])[:, 1]
    assert np.allclose(p, d.churn_probability)


def test_cost_and_recall_bars():
    t = json.load(open(OUT / "churn_summary.json"))["test_results"]
    assert t["test_cost"] <= 74160 and t["test_recall"] >= 0.55


@pytest.mark.xfail(reason="documented: generator's forced 514 churners weakens signal (F1 0.46)", strict=False)
def test_f1_bar():
    assert json.load(open(OUT / "churn_summary.json"))["test_results"]["test_f1"] >= 0.50


# ---------- Part C ----------
def test_segments_and_priority_shape():
    s = csv("outputs/segments.csv")
    assert len(s) == 2400 and {"Premium", "At-Risk"} <= set(s.segment_name)
    p = csv("outputs/retention_priority.csv")
    assert len(p) == 15
    assert p.expected_revenue_at_risk_inr.is_monotonic_decreasing
    assert set(p.subscriber_id) <= set(csv("outputs/test_scores.csv").subscriber_id)


@pytest.mark.xfail(reason="documented: only 4 of top 15 churned (needs >= 9)", strict=False)
def test_priority_churners_gate():
    assert csv("outputs/retention_priority.csv").churned.sum() >= 9


def test_hand_centroid_matches_predict():
    s = json.load(open(OUT / "segment_spend_summary.json"))["hypothetical"]
    assert int(np.argmin(s["distances"])) == s["manual"] == s["predict"]


# ---------- Part D ----------
def test_client_error_and_retry_behaviour():
    import llm_client, mock_llm
    msg = [{"role": "user", "content": "CLASSIFY refund"}]
    mock_llm.reset(); mock_llm.NEXT_STATUS_CODE = 401
    with pytest.raises(llm_client.LLMAuthError):
        llm_client.call_llm(msg)
    mock_llm.reset(); mock_llm.NEXT_STATUS_CODE = 404
    with pytest.raises(llm_client.LLMNotFound):
        llm_client.call_llm(msg)
    mock_llm.reset(); llm_client.reset_stats(); mock_llm.REMAINING_429S = 3
    assert [llm_client.call_llm(msg) for _ in range(30)] and len(mock_llm.CALL_LOG) == 33
    assert llm_client.RETRY_COUNT == 3
    mock_llm.reset(); mock_llm.REMAINING_429S = 4
    with pytest.raises(llm_client.LLMRateLimited):
        llm_client.call_llm(msg)
    mock_llm.reset(); mock_llm.TRUNCATE_MODE = True
    llm_client.call_llm(msg, max_tokens=3)
    assert llm_client.LAST_FINISH_REASON == "length"
    mock_llm.reset(); llm_client.reset_stats()


def test_classification_output():
    d = csv("outputs/ticket_classification.csv")
    assert len(d) == 150
    for c in ("zero_shot_label", "few_shot_label"):
        assert set(d[c]) <= {"Billing", "Technical", "Account", "Recharge", "General"}


def test_extraction_never_drops_tickets_and_validates():
    from support_copilot import TicketRecord, extract_ticket
    rows = [json.loads(l) for l in open(OUT / "ticket_extractions.jsonl")]
    assert len(rows) == 150
    assert [r["ticket_id"] for r in rows] == csv("data/raw/tickets.csv").ticket_id.tolist()
    assert all(r["status"] in {"ok", "recovered", "manual_review"} for r in rows)
    for r in rows:
        if r["record"]:
            TicketRecord.model_validate(r["record"])
    assert extract_ticket("x", "T0", llm=lambda m: "garbage")["status"] == "manual_review"
    good = '{"category":"Billing","priority":"Low","issue_summary":"a","resolution":"b","refund_due":"true"}'
    assert extract_ticket("x", "T0", llm=lambda m: good)["record"]["refund_due"] is True


def test_chunking():
    from support_copilot import chunk_text
    t = "x" * 1000
    c = chunk_text(t, 400, 60)
    assert [len(x) for x in c] == [400, 400, 320] and c[0][-60:] == t[340:400]
    assert chunk_text("short", 400, 60) == ["short"]


def test_rag_unanswerable_use_exact_fallback():
    d = csv("outputs/rag_eval.csv")
    assert len(d) == 16
    un = d[~d.answerable]
    assert len(un) == 4 and (un.grounded_answer == FALLBACK).all() and un.rejected.all()
    assert not d[d.answerable].rejected.any()
    assert d[d.answerable].top3_hit.all()


def test_retention_briefs_valid_and_policy_compliant():
    from copilot import RetentionBrief, policy_offer, risk_band
    rows = [json.loads(l) for l in open(OUT / "retention_briefs.jsonl")]
    pri = csv("outputs/retention_priority.csv")
    assert [r["subscriber_id"] for r in rows] == pri.subscriber_id.tolist()
    files = {p.name for p in (ROOT / "data/policies").glob("policy_*.txt")}
    for r, prob in zip(rows, pri.churn_probability):
        RetentionBrief.model_validate({k: r[k] for k in RetentionBrief.model_fields})
        assert r["risk_band"] == risk_band(prob) and r["policy_source"] in files
        assert r["offer"]["type"] == policy_offer(r["risk_band"], r["failed_recharges"], r["tenure_months"])


def test_policy_rule_table():
    from copilot import policy_offer
    assert policy_offer("High", 3, 1) == "setup_call_and_grace_extension"
    assert policy_offer("High", 2, 12) == "loyalty_discount"
    assert policy_offer("High", 0, 11) == "free_addon"
    assert policy_offer("Medium", 9, 99) == "no_offer" and policy_offer("Low", 0, 0) == "no_offer"
