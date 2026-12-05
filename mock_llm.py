"""Supplied offline mock LLM for the Tata Play retention copilot project.

This is a supplied script. Do not modify it.

Provides a deterministic `post(messages, temperature, max_tokens)` function that
emits short, rule-based responses for classification, extraction, RAG answering
and retention-brief generation. Also records call counts and can simulate
HTTP-style status codes (200, 400, 401, 404, 429) and finish reasons for
testing retry/error handling in llm_client.py.

Usage:
    from mock_llm import post
    response = post([{"role": "user", "content": "..."}], temperature=0.0, max_tokens=300)
    # response: dict with keys: status_code, text, finish_reason
"""

from __future__ import annotations

import json
import random
from typing import Any

SEED = 11
random.seed(SEED)

# Call log: each entry is (messages, temperature, max_tokens, response_dict)
CALL_LOG: list[tuple[list[dict], float, int, dict[str, Any]]] = []

# Status code to return on the next call (None = normal 200).
# Test code in llm_client.py can set this to simulate errors.
NEXT_STATUS_CODE: int | None = None

# Number of 429 responses to simulate before returning 200.
REMAINING_429S: int = 0

# When True, responses are truncated to max_tokens characters and
# finish_reason="length" is set.
TRUNCATE_MODE: bool = False

# When True, the mock ignores conversation history and treats each call
# as stateless (no memory across calls).
NO_MEMORY_MODE: bool = False


def reset() -> None:
    """Clear the call log and simulation flags."""
    CALL_LOG.clear()
    global NEXT_STATUS_CODE, REMAINING_429S, TRUNCATE_MODE, NO_MEMORY_MODE
    NEXT_STATUS_CODE = None
    REMAINING_429S = 0
    TRUNCATE_MODE = False
    NO_MEMORY_MODE = False


def _classification_response(subject: str, description: str) -> str:
    text = (subject + " " + description).lower()
    if any(w in text for w in ("billing", "charge", "refund", "duplicate", "payment")):
        return "Billing"
    if any(w in text for w in ("signal", "channel", "not working", "frozen", "box", "remote", "internet", "connectivity")):
        return "Technical"
    if any(w in text for w in ("upgrade", "plan", "new connection", "closure", "close")):
        return "Account"
    if any(w in text for w in ("recharge", "did not reflect")):
        return "Recharge"
    return "General"


def _ticket_record_response(subject: str, description: str, raw_ticket: str) -> str:
    category = _classification_response(subject, description)
    # Extract a subscriber ID if one appears in the raw text
    import re
    m = re.search(r"TP\d{5}", raw_ticket)
    subscriber_id = m.group(0) if m else None
    refund = "refund" in (subject + " " + description).lower()
    record = {
        "ticket_id": None,
        "subscriber_id": subscriber_id,
        "category": category,
        "priority": "Medium",
        "issue_summary": subject[:80],
        "resolution": "Awaiting agent review.",
        "refund_due": refund,
    }
    return json.dumps(record)


def _rag_response(question: str, chunks: list[str]) -> str:
    context = " ".join(chunks)
    ql = question.lower()
    if any(w in ql for w in ("unanswerable", "nothing", "unknown", "n/a")):
        return "I don't have enough information to answer that."
    if any(w in ql for w in ("retention", "churn", "risk", "offer", "discount", "loyalty", "grace")):
        return ("High-risk subscribers with at least 3 failed recharges are eligible for a setup call "
                "and grace extension. High-risk subscribers with tenure of 12 months or more receive a "
                "15 percent loyalty discount. Other high-risk subscribers receive a two-month free "
                "add-on. Medium and low risk subscribers receive no retention offer.")
    if any(w in ql for w in ("billing", "charge", "refund", "payment")):
        return ("Failed recharges are retried automatically within 24 hours. Customers may request a "
                "refund for duplicate charges within 30 days. Unsuccessful recharge amounts are credited "
                "back to the original payment method.")
    if any(w in ql for w in ("service", "outage", "signal", "technician")):
        return ("Service outages lasting more than 4 hours qualify for a pro-rated credit. Set-top box "
                "replacements are free within the first year of subscription.")
    if any(w in ql for w in ("privacy", "data", "share", "consent")):
        return ("Subscriber data is used only for service delivery and retention analytics. Personal "
                "information is not shared with third parties without consent.")
    if any(w in ql for w in ("escalat", "tier", "support")):
        return ("Tier 1 support handles basic billing and service queries. Tier 2 support handles "
                "technical faults and device replacements.")
    return "Based on the policy documents, I can help with that inquiry. Please contact support for details."


def _brief_response(subscriber_facts: str, segment: str, churn_prob: str, policy_chunks: list[str]) -> str:
    # Determine risk band
    try:
        prob = float(churn_prob)
    except ValueError:
        prob = 0.0
    if prob >= 0.40:
        band = "High"
    elif prob >= 0.20:
        band = "Medium"
    else:
        band = "Low"

    # Determine offer per policy rule
    failed_match = __import__("re").search(r"failed[:\s]*(\d+)", subscriber_facts)
    failed_count = int(failed_match.group(1)) if failed_match else 0
    tenure_match = __import__("re").search(r"tenure[:\s]*(\d+)", subscriber_facts)
    tenure = int(tenure_match.group(1)) if tenure_match else 0

    if band == "High" and failed_count >= 3:
        offer = {"type": "setup_call_and_grace_extension", "details": "Setup call and grace extension"}
    elif band == "High" and tenure >= 12:
        offer = {"type": "loyalty_discount", "details": "15% loyalty discount"}
    elif band == "High":
        offer = {"type": "free_addon", "details": "Two-month free add-on"}
    else:
        offer = {"type": "no_offer", "details": "No retention offer"}

    source = "policy_retention.txt"
    brief = {
        "subscriber_id": None,
        "risk_band": band,
        "churn_probability": round(prob, 4),
        "segment": segment,
        "offer": offer,
        "policy_source": source,
        "rationale": f"Subscriber risk band {band} based on churn probability {prob:.4f}.",
    }
    return json.dumps(brief)


def post(messages: list[dict], temperature: float = 0.0, max_tokens: int = 300) -> dict[str, Any]:
    """Emulate an LLM chat completion call.

    Parameters
    ----------
    messages : list of dict
        Chat messages with "role" and "content" keys.
    temperature : float
        Sampling temperature (ignored; deterministic output).
    max_tokens : int
        Maximum output tokens. When TRUNCATE_MODE is True, output is
        truncated to max_tokens characters with finish_reason="length".

    Returns
    -------
    dict
        {"status_code": int, "text": str, "finish_reason": str}
    """
    CALL_LOG.append((messages, temperature, max_tokens, {}))

    # Handle simulated status codes
    if NEXT_STATUS_CODE is not None:
        sc = NEXT_STATUS_CODE
        NEXT_STATUS_CODE = None
        return {"status_code": sc, "text": "", "finish_reason": "stop"}

    if REMAINING_429S > 0:
        REMAINING_429S -= 1
        return {"status_code": 429, "text": "", "finish_reason": "stop"}

    # Build the user content from messages
    user_content = ""
    for m in messages:
        if m.get("role") == "user":
            user_content = m.get("content", "")
            break

    # Determine response type based on content cues
    text = ""
    if "TICKET RECORD" in user_content or "pydantic" in user_content.lower() or "TicketRecord" in user_content:
        text = _ticket_record_response("", "", user_content)
    elif "POLICY ASSISTANT" in user_content or "retrieved" in user_content.lower() or "chunks" in user_content.lower():
        # Extract question from the prompt
        text = _rag_response(user_content, [])
    elif "RETENTION BRIEF" in user_content:
        text = _brief_response(user_content, "Unknown", "0.0", [])
    elif "CLASSIFY" in user_content.upper() or "category" in user_content.lower():
        text = _classification_response("", "", user_content)
    else:
        text = "I understand your request. How can I help?"

    # Truncation simulation
    finish_reason = "stop"
    if TRUNCATE_MODE and len(text) > max_tokens:
        text = text[:max_tokens]
        finish_reason = "length"

    # Update the last call log entry with the response
    CALL_LOG[-1] = (messages, temperature, max_tokens, {
        "status_code": 200,
        "text": text,
        "finish_reason": finish_reason,
    })

    return {"status_code": 200, "text": text, "finish_reason": finish_reason}
