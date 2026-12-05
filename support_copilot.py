"""Part D (A–C) — offline client demos, ticket classification/extraction, policy RAG.

Run:  python3 support_copilot.py
Writes outputs/ticket_classification.csv, ticket_extractions.jsonl, rag_eval.csv,
rag_eval_chunk200.csv and support_copilot_summary.json.

Every model call goes through llm_client.call_llm -> mock_llm.post (offline).
`copilot.py` imports the retrieval helpers defined here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field, ValidationError, field_validator

import llm_client
import mock_llm

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
POLICY_DIR = ROOT / "data" / "policies"
FALLBACK = "I don't have enough information to answer that."
LABELS = ["Billing", "Technical", "Account", "Recharge", "General"]
EMBED_DIM = 512


# =====================================================================
# A. Offline client demonstrations
# =====================================================================
def demo_client() -> dict:
    res: dict = {}
    msg = [{"role": "user", "content": "CLASSIFY: refund please"}]

    mock_llm.reset(); mock_llm.NEXT_STATUS_CODE = 401
    try:
        llm_client.call_llm(msg)
    except llm_client.LLMAuthError as e:
        res["401"] = f"{type(e).__name__}: {e}"
    mock_llm.reset(); mock_llm.NEXT_STATUS_CODE = 404
    try:
        llm_client.call_llm(msg)
    except llm_client.LLMNotFound as e:
        res["404"] = f"{type(e).__name__}: {e}"

    mock_llm.reset(); mock_llm.TRUNCATE_MODE = True
    text = llm_client.call_llm(msg, max_tokens=3)
    res["truncation"] = {"text": text, "finish_reason": llm_client.LAST_FINISH_REASON}

    # Memory: the mock is stateless. Second request does not see the first.
    mock_llm.reset()
    llm_client.call_llm([{"role": "user", "content": "My name is Asha."}])
    separate = llm_client.call_llm([{"role": "user", "content": "What is my name?"}])
    same_request = llm_client.call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "What is my name?"}])
    res["memory"] = {"separate_requests": separate, "same_request_history": same_request,
                     "note": "mock keys off the first user message only; no real memory"}

    # 3 recovered rate limits, then 30 simple calls -> 33 posts.
    mock_llm.reset(); llm_client.reset_stats(); mock_llm.REMAINING_429S = 3
    ok = sum(1 for _ in range(30) if llm_client.call_llm(msg))
    res["rate_limit"] = {"successful_calls": ok, "recovered_429s": llm_client.RETRY_COUNT,
                         "total_posts": len(mock_llm.CALL_LOG)}
    mock_llm.reset(); llm_client.reset_stats()
    return res


# =====================================================================
# B1. Classification
# =====================================================================
ROLE = {"human": "user", "system": "system", "ai": "assistant"}


def prompt_to_messages(prompt_value) -> list[dict]:
    return [{"role": ROLE[m.type], "content": m.content} for m in prompt_value.to_messages()]


# NOTE: the mock only reads the FIRST user message, and keyword-matches the whole
# text. Label definitions therefore live in the system message, and the human
# message holds only the ticket text plus the cue word "CLASSIFY".
WEAK = ChatPromptTemplate.from_messages([
    ("system", "Sort the ticket."),
    ("human", "CLASSIFY\nSubject: {subject}\nDescription: {description}")])
STRONG = ChatPromptTemplate.from_messages([
    ("system", "You are a support triage assistant. Reply with exactly one label from: "
               "Billing, Technical, Account, Recharge, General. No other words."),
    ("human", "CLASSIFY\nSubject: {subject}\nDescription: {description}")])
FEW_SHOT = ChatPromptTemplate.from_messages([
    ("system", "You are a support triage assistant. Reply with exactly one label from: "
               "Billing, Technical, Account, Recharge, General. No other words.\n"
               "Examples:\nWrong amount on card -> Billing\nBox frozen -> Technical\n"
               "Upgrade my plan -> Account\nTop-up missing -> Recharge"),
    ("human", "CLASSIFY\nSubject: {subject}\nDescription: {description}")])

# Reference label from the ticket SUBJECT (the customer-selected topic).
GOLD = {"Service interruption": "Technical", "Billing dispute": "Billing",
        "Plan upgrade request": "Account", "Set-top box issue": "Technical",
        "Recharge failed": "Recharge", "Channel not working": "Technical",
        "Remote control problem": "Technical", "Internet connectivity": "Technical",
        "Account closure": "Account", "New connection request": "Account"}


def classify(prompt: ChatPromptTemplate, row) -> str:
    chain = (prompt | RunnableLambda(prompt_to_messages) | RunnableLambda(llm_client.call_llm)
             | StrOutputParser())
    return chain.invoke({"subject": row.subject, "description": row.description}).strip()


def run_classification(tickets: pd.DataFrame) -> dict:
    out = tickets[["ticket_id", "subject", "description"]].copy()
    stats = {}
    for name, prompt in (("weak", WEAK), ("zero_shot", STRONG), ("few_shot", FEW_SHOT)):
        mock_llm.reset(); llm_client.reset_stats()
        if name == "weak":  # inject 3 rate limits so recovery is exercised once
            mock_llm.REMAINING_429S = 3
        preds = [classify(prompt, r) for r in tickets.itertuples()]
        gold = tickets["subject"].map(GOLD)
        stats[name] = {"valid_labels": int(sum(p in LABELS for p in preds)),
                       "accuracy_vs_subject": round(float(np.mean([p == g for p, g in zip(preds, gold)])), 4),
                       "recovered_429s": llm_client.RETRY_COUNT,
                       "label_counts": pd.Series(preds).value_counts().to_dict()}
        out[f"{name}_label"] = preds
    mock_llm.reset(); llm_client.reset_stats()
    out["gold_label_from_subject"] = tickets["subject"].map(GOLD)
    out.to_csv(OUT / "ticket_classification.csv", index=False)
    # Residual errors of the best prompt
    err = out[out["few_shot_label"] != out["gold_label_from_subject"]]
    stats["few_shot_errors"] = int(len(err))
    stats["few_shot_error_pairs"] = (err.groupby(["gold_label_from_subject", "few_shot_label"]).size()
                                     .reset_index(name="n").to_dict(orient="records"))
    return stats


# =====================================================================
# B2. Extraction with Pydantic + retries
# =====================================================================
class TicketRecord(BaseModel):
    """Structured support ticket."""
    ticket_id: Optional[str] = None
    subscriber_id: Optional[str] = Field(default=None, description="TP + 5 digits")
    category: Literal["Billing", "Technical", "Account", "Recharge", "General"]
    priority: Literal["Low", "Medium", "High"]
    issue_summary: str = Field(max_length=80)
    resolution: str
    refund_due: bool

    @field_validator("subscriber_id")
    @classmethod
    def _sid(cls, v):
        if v is not None and not re.fullmatch(r"TP\d{5}", v):
            raise ValueError("subscriber_id must look like TP00001")
        return v


PARSER = PydanticOutputParser(pydantic_object=TicketRecord)
EXTRACT = ChatPromptTemplate.from_messages([
    ("system", "Extract one support ticket as a JSON object.\n{format_instructions}"),
    ("human", "{raw}")]).partial(format_instructions=PARSER.get_format_instructions())


def raw_ticket_text(r) -> str:
    return (f"TICKET RECORD\nticket_id: {r.ticket_id}\nsubscriber_id: {r.subscriber_id}\n"
            f"created_at: {r.created_at}\npriority: {r.priority}\n"
            f"subject: {r.subject}\ndescription: {r.description}")


def extract_ticket(raw: str, ticket_id: str, llm=llm_client.call_llm, max_retries: int = 2,
                   subject: str = "") -> dict:
    """Return {status, record|None, attempts, first_failure}. Never raises."""
    messages = prompt_to_messages(EXTRACT.invoke({"raw": raw}))
    first_failure = None
    for attempt in range(max_retries + 1):
        try:
            reply = llm(messages)
        except Exception as e:  # client error: treat as a failed attempt
            reply, err = "", f"client error {type(e).__name__}"
        else:
            try:
                rec = PARSER.parse(reply)
                if rec.ticket_id is None:
                    rec.ticket_id = ticket_id
                if not rec.issue_summary.strip() and subject:  # mock returns an empty summary
                    rec.issue_summary = subject[:80]
                return {"ticket_id": ticket_id, "status": "ok" if attempt == 0 else "recovered",
                        "attempts": attempt + 1, "first_failure": first_failure,
                        "record": rec.model_dump()}
            except Exception as e:
                err = f"{type(e).__name__}: {str(e)[:200]}"
        first_failure = first_failure or err.split(":")[0]
        messages = messages + [{"role": "assistant", "content": reply},
                               {"role": "user", "content": f"VALIDATION ERROR: {err}. Return corrected JSON only."}]
    return {"ticket_id": ticket_id, "status": "manual_review", "attempts": max_retries + 1,
            "first_failure": first_failure, "record": None}


def demo_pydantic() -> dict:
    coerced = TicketRecord.model_validate({"category": "Billing", "priority": "High", "issue_summary": "x",
                                           "resolution": "r", "refund_due": "true"})
    fails = {}
    for label, bad in (("bad_category", {"category": "Sales", "priority": "High", "issue_summary": "x",
                                          "resolution": "r", "refund_due": True}),
                       ("bad_subscriber_id", {"subscriber_id": "X1", "category": "Billing", "priority": "Low",
                                              "issue_summary": "x", "resolution": "r", "refund_due": False})):
        try:
            TicketRecord.model_validate(bad)
        except ValidationError as e:
            fails[label] = e.errors()[0]["type"]
    # retry path with a scripted LLM: bad JSON, then bad category, then valid
    replies = iter(["not json", '{"category":"Sales","priority":"Low","issue_summary":"a","resolution":"b","refund_due":false}',
                    '{"category":"Billing","priority":"Low","issue_summary":"a","resolution":"b","refund_due":false}'])
    recovered = extract_ticket("t", "T9999", llm=lambda m: next(replies))
    always_bad = extract_ticket("t", "T9998", llm=lambda m: "garbage")
    return {"coercion_refund_due_str_true": coerced.refund_due, "validation_failures": fails,
            "scripted_retry_status": recovered["status"], "scripted_retry_attempts": recovered["attempts"],
            "always_bad_status": always_bad["status"]}


def run_extraction(tickets: pd.DataFrame) -> dict:
    mock_llm.reset(); llm_client.reset_stats()
    rows = [extract_ticket(raw_ticket_text(r), r.ticket_id, subject=r.subject) for r in tickets.itertuples()]
    with open(OUT / "ticket_extractions.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    recs = [r["record"] for r in rows if r["record"]]
    return {"rows": len(rows),
            "statuses": pd.Series([r["status"] for r in rows]).value_counts().to_dict(),
            "first_failure_types": pd.Series([r["first_failure"] for r in rows if r["first_failure"]]).value_counts().to_dict(),
            "refund_due_count": int(sum(x["refund_due"] for x in recs)),
            "missing_subscriber_id": int(sum(x["subscriber_id"] is None for x in recs)),
            "categories": pd.Series([x["category"] for x in recs]).value_counts().to_dict()}


# =====================================================================
# C. Policy retrieval and grounded answers
# =====================================================================
def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Fixed character windows; each new window starts `size - overlap` after the last.
    Stops once a window reaches the end of the text (no tail-only fragment)."""
    chunks, start = [], 0
    while True:
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return chunks


STOP = set("the a an of to for and or is are in on at by with be do does how what which who my i can it "
           "that this from as if any all not no".split())


def _tok(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


_IDF: dict[str, float] = {}


def _fit_idf() -> dict[str, float]:
    """IDF over the individual policy lines (a corpus statistic independent of chunk size).
    Words that never occur in the policies get weight 0, so off-topic questions
    end up with (near-)zero similarity to everything."""
    if not _IDF:
        lines = [ln for p in sorted(POLICY_DIR.glob("policy_*.txt")) for ln in p.read_text().splitlines() if ln.strip()]
        df: dict[str, int] = {}
        for ln in lines:
            for t in {_stem(w) for w in _tok(ln)}:
                df[t] = df.get(t, 0) + 1
        for t, c in df.items():
            _IDF[t] = math.log((len(lines) + 1) / (c + 1)) + 1.0
    return _IDF


def hash_embed(text: str) -> np.ndarray:
    """Deterministic offline embedding: IDF-weighted hashed stemmed unigrams + bigrams, L2-normalised."""
    idf = _fit_idf()
    toks = [_stem(w) for w in _tok(text)]
    v = np.zeros(EMBED_DIM, dtype=np.float32)
    for t in toks:
        if t in idf:
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % (EMBED_DIM - 1)] += idf[t]
    for x, y in zip(toks, toks[1:]):
        if x in idf and y in idf:
            v[int(hashlib.md5(f"{x}_{y}".encode()).hexdigest(), 16) % (EMBED_DIM - 1)] += 0.7 * min(idf[x], idf[y])
    n = np.linalg.norm(v)
    if n == 0:  # nothing in common with the policies: reserved last dimension, similarity ~0
        v[-1] = 1.0
        n = 1.0
    return v / n


def build_embedding_function():
    """Hashing embedder by default (works offline). EMBEDDING_BACKEND=onnx -> Chroma's
    default MiniLM ONNX model (downloads ~80 MB once)."""
    import os
    from chromadb import EmbeddingFunction
    if os.environ.get("EMBEDDING_BACKEND", "hash").lower() == "onnx":
        from chromadb.utils import embedding_functions
        return embedding_functions.DefaultEmbeddingFunction()

    class HashEmbedding(EmbeddingFunction):
        def __init__(self): pass
        def __call__(self, input):
            return [hash_embed(t) for t in input]
        @staticmethod
        def name(): return "tataplay-hash-embedding"
        def get_config(self): return {}
        @staticmethod
        def build_from_config(config): return HashEmbedding()
    return HashEmbedding()


def build_collection(size: int = 400, overlap: int = 60, name: str | None = None):
    import chromadb
    client = chromadb.Client()  # in-memory
    col = client.create_collection(name or f"policies-{size}-{overlap}",
                                   embedding_function=build_embedding_function(),
                                   configuration={"hnsw": {"space": "cosine"}})
    ids, docs, metas = [], [], []
    for p in sorted(POLICY_DIR.glob("policy_*.txt")):
        for i, c in enumerate(chunk_text(p.read_text(), size, overlap)):
            ids.append(f"{p.name}::{i}"); docs.append(c); metas.append({"source": p.name, "chunk": i})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col


def retrieve(col, question: str, k: int = 3) -> list[dict]:
    r = col.query(query_texts=[question], n_results=min(k, col.count()))
    return [{"id": i, "text": d, "source": m["source"], "chunk": m["chunk"], "similarity": 1 - dist}
            for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])]


# question, expected source file (None = unanswerable), fact that must be retrieved/stated
QUESTIONS = [
    ("How soon are failed recharges retried?", "policy_billing.txt", "24 hours"),
    ("Can I get a refund for a duplicate charge?", "policy_billing.txt", "30 days"),
    ("Where do unsuccessful recharge amounts go?", "policy_billing.txt", "original payment method"),
    ("Can I turn off auto-renewal?", "policy_billing.txt", "auto-renewal"),
    ("How long must a service outage last to earn a credit?", "policy_service.txt", "4 hours"),
    ("Are set-top box replacements free?", "policy_service.txt", "first year"),
    ("How fast is a technician visit scheduled after a fault report?", "policy_service.txt", "48 hours"),
    ("Is my personal information shared with third parties?", "policy_privacy.txt", "without consent"),
    ("How long is viewing history kept?", "policy_privacy.txt", "90 days"),
    ("What does Tier 2 support handle?", "policy_escalation.txt", "technical faults"),
    ("When does an unresolved ticket go to Tier 3?", "policy_escalation.txt", "72 hours"),
    ("What offer do high-risk subscribers with many failed recharges get?", "policy_retention.txt", "setup call"),
    ("What is the capital of France?", None, None),
    ("How do I bake a chocolate cake?", None, None),
    ("Which cricket team won the last world cup?", None, None),
    ("What is the share price of Tata Motors?", None, None),
]


def keyword_baseline(question: str, files: dict[str, str]) -> str:
    """Deterministic baseline: file with the most overlapping (stemmed) words."""
    q = {_stem(w) for w in _tok(question)}
    return max(sorted(files), key=lambda f: len(q & {_stem(w) for w in _tok(files[f])}))


RAG = ChatPromptTemplate.from_messages([
    ("human", "POLICY ASSISTANT. Answer using ONLY the policy excerpts below. If they do not contain the "
              "answer, reply exactly: " + FALLBACK + "\n\nExcerpts:\n{context}\n\nQuestion: {question}")])
UNGROUNDED = ChatPromptTemplate.from_messages([("human", "POLICY ASSISTANT. Question: {question}")])


def answer(col, question: str, threshold: float) -> tuple[str, list[dict]]:
    hits = retrieve(col, question)
    if hits[0]["similarity"] < threshold:
        return FALLBACK, hits  # model is not called
    ctx = "\n---\n".join(f"[{h['source']}] {h['text']}" for h in hits)
    msgs = prompt_to_messages(RAG.invoke({"context": ctx, "question": question}))
    return llm_client.call_llm(msgs), hits


def evaluate_rag(size: int, overlap: int, csv_name: str) -> dict:
    mock_llm.reset(); llm_client.reset_stats()
    col = build_collection(size, overlap)
    files = {p.name: p.read_text() for p in POLICY_DIR.glob("policy_*.txt")}
    retr = [(q, src, fact, retrieve(col, q)) for q, src, fact in QUESTIONS]
    ans = [h[0]["similarity"] for q, s, f, h in retr if s]
    unans = [h[0]["similarity"] for q, s, f, h in retr if not s]
    lo_ans, hi_unans = min(ans), max(unans)
    threshold = round((lo_ans + hi_unans) / 2, 4)
    separable = lo_ans > hi_unans
    rows = []
    for q, src, fact, hits in retr:
        text, _ = answer(col, q, threshold)
        ungr = llm_client.call_llm(prompt_to_messages(UNGROUNDED.invoke({"question": q})))
        top3_text = " ".join(h["text"] for h in hits).lower()
        rows.append({
            "chunk_size": size, "question": q, "answerable": src is not None, "expected_source": src,
            "top1_source": hits[0]["source"], "top3_sources": "|".join(h["source"] for h in hits),
            "top3_similarities": "|".join(f"{h['similarity']:.4f}" for h in hits),
            "top1_similarity": round(hits[0]["similarity"], 4),
            "top1_hit": src is not None and hits[0]["source"] == src,
            "top3_hit": src is not None and src in {h["source"] for h in hits},
            "keyword_baseline_source": keyword_baseline(q, files),
            "expected_fact": fact, "fact_in_top3": bool(fact and fact.lower() in top3_text),
            "rejected": text == FALLBACK, "grounded_answer": text,
            "fact_in_grounded_answer": bool(fact and fact.lower() in text.lower()),
            "ungrounded_answer": ungr})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / csv_name, index=False)
    a = df[df["answerable"]]
    return {"chunk_size": size, "overlap": overlap, "n_chunks": col.count(),
            "top1_accuracy": round(a["top1_hit"].mean(), 4), "top3_accuracy": round(a["top3_hit"].mean(), 4),
            "keyword_baseline_accuracy": round(float((a["keyword_baseline_source"] == a["expected_source"]).mean()), 4),
            "answerable_top1_sim_range": [round(min(ans), 4), round(max(ans), 4)],
            "unanswerable_top1_sim_range": [round(min(unans), 4), round(max(unans), 4)],
            "threshold": threshold, "ranges_separable": separable,
            "gap": round(lo_ans - hi_unans, 4),
            "unanswerable_rejected": int(df[~df["answerable"]]["rejected"].sum()),
            "answerable_wrongly_rejected": int(a["rejected"].sum()),
            "fact_top3_coverage": f"{int(a['fact_in_top3'].sum())}/{len(a)}",
            "grounded_fact_coverage": f"{int(a['fact_in_grounded_answer'].sum())}/{len(a)}",
            "embedding_backend": __import__('os').environ.get("EMBEDDING_BACKEND", "hash")}


# =====================================================================
def main() -> None:
    OUT.mkdir(exist_ok=True)
    tickets = pd.read_csv(ROOT / "data" / "raw" / "tickets.csv")
    summary = {"client": demo_client()}
    print("client:", json.dumps(summary["client"], indent=1))
    summary["classification"] = run_classification(tickets)
    print("classification:", json.dumps(summary["classification"], indent=1))
    summary["pydantic_demo"] = demo_pydantic()
    print("pydantic:", summary["pydantic_demo"])
    summary["extraction"] = run_extraction(tickets)
    print("extraction:", summary["extraction"])
    summary["rag_400"] = evaluate_rag(400, 60, "rag_eval.csv")
    summary["rag_200"] = evaluate_rag(200, 30, "rag_eval_chunk200.csv")
    print("rag:", json.dumps({k: summary[k] for k in ("rag_400", "rag_200")}, indent=1))
    (OUT / "support_copilot_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("Part D (A-C) complete.")


if __name__ == "__main__":
    main()
