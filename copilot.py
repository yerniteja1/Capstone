"""Part D (D) — policy-grounded retention briefs for the top-15 revenue-at-risk subscribers.

Run:  python3 copilot.py     (after train_churn.py, segment_and_spend.py, support_copilot.py)
Writes outputs/retention_briefs.jsonl and outputs/retention_briefs_summary.json.

Flow per subscriber: SQLite facts -> shared features.py -> saved churn model re-score
(assert == retention_priority.csv to 4 dp) -> risk band -> segment -> top-3 policy
chunks -> LLM JSON -> Pydantic validation + consistency checks (2 retries) -> policy-rule check.
If the LLM output never passes, a deterministic rule-based brief is written instead and
marked generated_by="rule_fallback" (see notes.md: the supplied mock hard-codes
probability 0.0 / segment "Unknown" / subscriber_id null, so it always fails the checks).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError

import features
import llm_client
import mock_llm
import support_copilot as sc

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
DB = ROOT / "data" / "tataplay.db"
MAX_RETRIES = 2


class Offer(BaseModel):
    type: Literal["setup_call_and_grace_extension", "loyalty_discount", "free_addon", "no_offer"]
    details: str


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    churn_probability: float
    segment: str
    offer: Offer
    policy_source: str
    rationale: str


def risk_band(p: float) -> str:
    return "High" if p >= 0.40 else "Medium" if p >= 0.20 else "Low"


def policy_offer(band: str, failed: int, tenure: int) -> str:
    """Retention policy rule (data/policies/policy_retention.txt)."""
    if band == "High" and failed >= 3:
        return "setup_call_and_grace_extension"
    if band == "High" and tenure >= 12:
        return "loyalty_discount"
    if band == "High":
        return "free_addon"
    return "no_offer"


OFFER_TEXT = {"setup_call_and_grace_extension": "Setup call and grace extension",
              "loyalty_discount": "15% loyalty discount",
              "free_addon": "Two-month free add-on", "no_offer": "No retention offer"}

PROMPT = """RETENTION BRIEF
You are a retention analyst. Return ONE JSON object with keys: subscriber_id, risk_band, \
churn_probability, segment, offer {{type, details}}, policy_source, rationale.
Offer types: setup_call_and_grace_extension, loyalty_discount, free_addon, no_offer.
Subscriber facts: subscriber_id: {sid}; name: {name}; city: {city}; plan: {plan}; \
tenure: {tenure} months; failed: {failed}; successful: {success}; auto_renew: {auto_renew}
Churn probability: {prob:.4f}; risk band: {band}; segment: {segment}
Policy excerpts:
{context}"""


def facts_from_sqlite(conn: sqlite3.Connection, sid: str) -> dict:
    row = conn.execute(
        "SELECT s.name, s.city, p.plan_name, s.tenure_months, s.auto_renew "
        "FROM subscribers s JOIN plans p ON s.plan_id = p.plan_id WHERE s.subscriber_id = ?", (sid,)).fetchone()
    start = (features.OBSERVATION_DATE - features.SIX_MONTHS).strftime("%Y-%m-%d")
    end = features.OBSERVATION_DATE.strftime("%Y-%m-%d") + " 23:59:59"
    counts = dict(conn.execute(
        "SELECT status, COUNT(*) FROM recharges WHERE subscriber_id = ? AND recharge_date >= ? "
        "AND recharge_date <= ? GROUP BY status", (sid, start, end)).fetchall())
    return {"name": row[0], "city": row[1], "plan": row[2], "tenure": int(row[3]), "auto_renew": row[4],
            "failed": int(counts.get("failed", 0)), "success": int(counts.get("success", 0))}


def build_brief(sid: str, ctx: dict) -> dict:
    facts = facts_from_sqlite(ctx["conn"], sid)
    feat_row = ctx["features"].loc[ctx["features"]["subscriber_id"] == sid]
    assert len(feat_row) == 1, f"{sid}: expected one feature row"
    # the SQL window counts must agree with the shared feature builder
    assert facts["failed"] == int(feat_row["failed_recharge_count"].iloc[0]), f"{sid}: failed count mismatch"
    prob = float(ctx["model"].predict_proba(feat_row[features.ALL_FEATURES])[:, 1][0])
    expected = float(ctx["priority"].loc[ctx["priority"]["subscriber_id"] == sid, "churn_probability"].iloc[0])
    assert round(prob, 4) == round(expected, 4), f"{sid}: re-score {prob:.4f} != priority {expected:.4f}"
    band = risk_band(prob)
    segment = ctx["segments"][sid]
    hits = sc.retrieve(ctx["col"], f"retention offer for {band} risk subscriber with failed recharges and tenure", 3)
    context = "\n".join(f"[{h['source']}] {h['text'].strip()}" for h in hits)
    correct_offer = policy_offer(band, facts["failed"], facts["tenure"])
    prompt = PROMPT.format(sid=sid, name=facts["name"], city=facts["city"], plan=facts["plan"],
                           tenure=int(facts["tenure"]), failed=int(facts["failed"]), success=facts["success"],
                           auto_renew=facts["auto_renew"], prob=prob, band=band, segment=segment, context=context)
    messages = [{"role": "user", "content": prompt}]
    valid_sources = {p.name for p in sc.POLICY_DIR.glob("policy_*.txt")}

    attempts, errors, brief = 0, [], None
    for attempt in range(MAX_RETRIES + 1):
        attempts += 1
        reply = llm_client.call_llm(messages)
        try:
            cand = RetentionBrief.model_validate_json(reply)
            problems = []
            if cand.subscriber_id != sid: problems.append(f"subscriber_id {cand.subscriber_id!r} != {sid}")
            if cand.risk_band != band: problems.append(f"risk_band {cand.risk_band} != {band}")
            if cand.policy_source not in valid_sources: problems.append("policy_source not a policy file")
            if cand.offer.type != correct_offer: problems.append(f"offer {cand.offer.type} != {correct_offer}")
            if problems:
                raise ValueError("; ".join(problems))
            brief, generated_by = cand.model_dump(), "llm"
            break
        except (ValidationError, ValueError) as e:
            errors.append(str(e).splitlines()[0][:160])
            messages = messages + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": f"VALIDATION ERROR: {errors[-1]}. Return corrected JSON only."}]
    if brief is None:  # deterministic policy-rule brief, validated by the same schema
        generated_by = "rule_fallback"
        brief = RetentionBrief(
            subscriber_id=sid, risk_band=band, churn_probability=round(prob, 4), segment=segment,
            offer=Offer(type=correct_offer, details=OFFER_TEXT[correct_offer]),
            policy_source="policy_retention.txt",
            rationale=(f"{band} risk (p={prob:.4f}); {facts['failed']} failed recharges, "
                       f"{facts['tenure']} months tenure; segment {segment}. Policy rule applied: {OFFER_TEXT[correct_offer]}.")
        ).model_dump()
    return {**brief, "generated_by": generated_by, "llm_attempts": attempts, "llm_errors": errors,
            "failed_recharges": facts["failed"], "tenure_months": facts["tenure"],
            "retrieved_sources": [h["source"] for h in hits]}


def main() -> None:
    mock_llm.reset(); llm_client.reset_stats()
    priority = pd.read_csv(OUT / "retention_priority.csv")
    seg = pd.read_csv(OUT / "segments.csv").set_index("subscriber_id")["segment_name"].to_dict()
    ctx = {"conn": sqlite3.connect(DB), "features": features.build_features(),
           "model": joblib.load(OUT / "churn_model.joblib"), "priority": priority, "segments": seg,
           "col": sc.build_collection(400, 60, "policies-briefs")}
    briefs = [build_brief(sid, ctx) for sid in priority["subscriber_id"]]
    with open(OUT / "retention_briefs.jsonl", "w") as f:
        for b in briefs:
            f.write(json.dumps(b) + "\n")

    df = pd.DataFrame(briefs)
    # policy-rule audit, recomputed independently from the written rows
    ok = [policy_offer(r.risk_band, r.failed_recharges, r.tenure_months) == r.offer["type"] for r in df.itertuples()]
    summary = {"briefs": len(df), "valid_schema": len(df), "policy_rule_correct": int(sum(ok)),
               "generated_by": df["generated_by"].value_counts().to_dict(),
               "risk_bands": df["risk_band"].value_counts().to_dict(),
               "offers": df["offer"].map(lambda o: o["type"]).value_counts().to_dict(),
               "first_attempt_errors_sample": df["llm_errors"].map(lambda e: e[0] if e else None).dropna().value_counts().head(3).to_dict()}
    (OUT / "retention_briefs_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    assert len(df) == 15 and all(ok)
    print("Part D (D) complete.")


if __name__ == "__main__":
    main()
