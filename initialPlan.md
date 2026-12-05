Tata Play Subscriber Retention & Support Copilot — Capstone Project
Tata Play serves millions of households across India with satellite TV and broadband plans, and every month a share of those subscribers quietly leaves. Three problems keep coming back in the weekly retention review: the subscriber and recharge exports are messy and nobody fully trusts them, the retention desk cannot tell which subscribers are about to cancel or how much monthly revenue each of them puts at risk, and the support desk answers thousands of free-text tickets and policy questions by hand. The Head of Subscriber Experience has asked a small data and AI team to build one internal tool that tackles all three: a Subscriber Retention & Support Copilot.

You are that team. Over 14 days you will build the Copilot as one repository, in four connected Parts. Part A turns the raw exports into a trusted database. Part B uses that database to predict which subscribers will cancel next month, while avoiding the classic traps (leakage, unreliable single splits, an alert threshold that ignores what mistakes cost). Part C groups subscribers into segments and predicts the revenue each one would bring next cycle, then combines this with Part B into a ranked list of revenue at risk. Part D builds the language-model side: a ticket classifier, a validated ticket-extraction pipeline, a policy question-answering assistant grounded in the company's own policy documents, and finally a retention-brief writer that pulls together the database (Part A), the churn model (Part B), the segments (Part C) and the policy retrieval built in Part D. Every Part consumes what the previous Parts produced, so an early mistake travels forward — the numeric checkpoints in this brief let you catch it early.

All data in this project is synthetic and fictional, produced by a script given below. The brand name is used only to frame the scenario; nothing here is real Tata Play data, policy or pricing. All monetary values are in Indian Rupees (INR).

Total marks: 100 · One deliverable: a single public GitHub repository containing the complete Copilot (data pipeline, SQL, models, segments, language-model pipelines, retrieval assistant, retention-brief writer) and one README.md that documents it.

Part	Title	Marks
A	Data Foundation: Audit, Clean, Store, Query	16
B	Churn Prediction You Can Trust	28
C	Segments, Spend Model and Revenue at Risk	18
D	Support Copilot: Prompts, Validation, Retrieval, Retention Briefs	38
Submission Guidelines (read first)
One submission for the whole project: a single public GitHub repository link. There are no per-Part submissions. The repository must be readable without logging in.
One branch, named main. All of your work must live on the main branch, and the link you submit must point to that exact branch (for example https://github.com/<user>/<repo>/tree/main). A link to any other branch, or a link that does not clearly resolve to a branch, will not be graded.
One link holds everything. The repository link is the whole deliverable. Do not place any other link inside the repository or the README for a grader to open (no hosted notebook, no shared sheet or document, no deployed app, no dashboard, no second repository); any such link will not be opened or graded. Every number, table and explanation the tasks ask for goes into README.md as text.
Text only. Code goes in the repository and everything else is text in README.md. No images, screenshots, PDFs, slide decks, presentations, video or audio are required or accepted. Charts are optional, are not graded, and must not be committed; describe every finding in numbers and words.
No paid or account-gated service is needed anywhere in this project. Every language-model call goes through the supplied offline file mock_llm.py (given verbatim below), which needs no API key, no account, no network and no money. The embedding model used in Part D is a free, open-source model that downloads once (the model itself is about 90 MB; installing sentence-transformers also installs PyTorch, which is a much larger download; no key or account) the first time it is loaded and is cached afterwards; a one-time internet connection is therefore needed for that download. If PyTorch 2.6 or newer cannot be installed on your machine (for example on an Intel Mac), Part D task 4(b) allows Chroma's built-in ONNXMiniLM_L6_V2 embedding function instead: it runs the same all-MiniLM-L6-v2 model without PyTorch (one-time download of about 80 MB, no key or account). You may optionally point your client at a real hosted model on your own, but nothing in this brief or its grading depends on it; if you do, read the key from an environment variable, keep it in a .env file that is listed in .gitignore, and never commit it.
Allowed libraries: the Python standard library (including sqlite3, re, json, time, random, math, csv, os, glob), pandas, numpy, scikit-learn, joblib, pydantic (v2), langchain-core, chromadb (including its built-in ONNXMiniLM_L6_V2 embedding function), sentence-transformers (not needed if you use that built-in function) and requests (only for the optional real-endpoint mode). Use Python 3.11 or 3.12 (the current releases of pandas, scikit-learn and langchain-core do not install on Python 3.10); SQLite 3.25 or newer (window functions) — the version bundled with current Python releases is enough.
Reproducibility is graded. A grader will clone your repository into a clean folder, create a virtual environment, run the commands in your README's Reproduce section in order, and compare the results with the checkpoints in this brief. Fixed random seeds are specified wherever randomness appears.
Originality and academic integrity. The two supplied files generate_data.py and mock_llm.py must be used unmodified; everything else must be your own work. You may consult library documentation. Copying another student's code is a violation of academic integrity and will be treated as such.
Deadline: 14 days from the day the brief is released, as confirmed by the programme administration. A suggested (non-binding) pacing: Part A days 1–3, Part B days 4–7, Part C days 8–9, Part D days 10–14.
Reference checkpoints. Numbers marked reference below were produced by running the supplied scripts with Python 3.11 and these library versions: pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0 (only if you use it), joblib 1.6.0. If your numbers differ slightly, install exactly these versions (pip install package==version) and say which versions you used in the README. Counts, sums and mock-model outputs are exact. Values from scikit-learn estimators and from the embedding model carry the stated tolerance (the reference similarities come from SentenceTransformerEmbeddingFunction; Chroma's ONNXMiniLM_L6_V2 gives the same numbers to within 0.001, and every Part D task 4 reference below holds with either). If a task says "report", the number goes into the matching Part section of the README.
The Supplied Files
Create these two files at the repository root, copy them exactly, and commit them unmodified.

generate_data.py
Run python generate_data.py once. It writes data/raw/plans.csv, subscribers.csv, recharges.csv, tickets.csv, few_shot_examples.csv, policy_eval.csv and five policy text files in data/policies/. Its last line of output must be exactly:

generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5

"""generate_data.py -- deterministic synthetic data for the Tata Play Subscriber Retention & Support Copilot capstone.
Run:  python generate_data.py        (writes ./data/raw/*.csv and ./data/policies/*.txt)
Uses only the Python standard library. All data is synthetic and fictional."""
import csv, math, os, random
from datetime import date, timedelta

rng = random.Random(42)
RAW, POL = os.path.join("data", "raw"), os.path.join("data", "policies")
os.makedirs(RAW, exist_ok=True); os.makedirs(POL, exist_ok=True)

SNAP = date(2026, 3, 31)                      # observation window ends here; churn is measured in April 2026
PLANS = [("P01", "Basic Lite", 199, 0, 80), ("P02", "Basic", 299, 0, 140), ("P03", "Standard", 449, 0, 220),
         ("P04", "Standard HD", 599, 1, 260), ("P05", "Premium", 799, 1, 320), ("P06", "Premium Plus", 999, 1, 380)]
PRICE = {p[0]: p[2] for p in PLANS}
CITIES = ["Chennai", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Kolkata"]
CITY_ALT = {"Chennai": ["chennai", "Madras"], "Mumbai": ["mumbai", "Bombay"], "Bengaluru": ["bengaluru", "Bangalore", "BENGALURU "],
            "Delhi": ["delhi", "New Delhi"], "Hyderabad": ["hyderabad", "Hyd"], "Pune": ["pune", "PUNE"],
            "Kolkata": ["kolkata", "Calcutta"]}
ARCH = {  # weight, plan weights P01..P06, tenure range, weekly hours (mean, sd), max add-on packs
    "binge":  (0.20, [0, 0, 0.05, 0.15, 0.45, 0.35], (12, 60), (34, 5), 3),
    "family": (0.33, [0.03, 0.10, 0.45, 0.30, 0.10, 0.02], (6, 48), (21, 4), 2),
    "budget": (0.28, [0.35, 0.50, 0.12, 0.03, 0, 0], (3, 40), (7, 2), 1),
    "newbie": (0.19, [0.10, 0.25, 0.30, 0.20, 0.10, 0.05], (0, 6), (13, 3), 1),
}
N = 2400

def clip(x, lo, hi):
    return max(lo, min(hi, x))

# ---------------------------------------------------------------- plans
with open(os.path.join(RAW, "plans.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["plan_id", "plan_name", "monthly_price_inr", "hd_included", "channel_count"])
    w.writerows(PLANS)

# ---------------------------------------------------------------- subscribers + recharges
subs, rech, rid = [], [], 0
for i in range(1, N + 1):
    sid = f"TP{i:05d}"
    a = rng.choices(list(ARCH), weights=[v[0] for v in ARCH.values()])[0]
    _, pw, (t0, t1), (hmu, hsd), addmax = ARCH[a]
    plan = rng.choices([p[0] for p in PLANS], weights=pw)[0]
    tenure = rng.randint(t0, t1)
    city = rng.choices(CITIES, weights=[16, 20, 18, 17, 12, 10, 7])[0]
    age = int(clip(round(rng.gauss(38, 11)), 18, 70))
    hours = round(clip(rng.gauss(hmu, hsd), 2, 60), 1)
    hd = round(clip(0.70 * hours + rng.gauss(0, 1.6), 0, 60), 1)
    sports = round(clip(0.45 * hours + rng.gauss(0, 1.6), 0, 40), 1)
    channels = int(clip(round(0.38 * hours + rng.gauss(0, 1.5)), 3, 30))
    addons = rng.randint(0, addmax)
    monthly = PRICE[plan] + 49 * addons
    pay = rng.choices(["UPI", "Card", "NetBanking", "Cash"], weights=[50, 20, 10, 20])[0]
    auto = "Yes" if rng.random() < {"UPI": 0.55, "Card": 0.70, "NetBanking": 0.50, "Cash": 0.0}[pay] else "No"
    calls = rng.choices([0, 1, 2, 3, 4, 5, 6], weights=[30, 25, 18, 12, 8, 5, 2])[0]
    pf = clip(0.04 + 0.04 * calls, 0, 0.45)             # chance that a recharge attempt fails
    cycles = min(6, tenure)                              # monthly cycles Oct 2025 .. Mar 2026 that exist for this subscriber
    anchor = rng.randint(1, 26)
    nfail, last_succ = 0, None
    for c in range(cycles):
        m = 3 - (cycles - 1 - c)
        y, mo = (2026, m) if m >= 1 else (2025, m + 12)
        d = date(y, mo, clip(anchor + rng.randint(-2, 2), 1, 28))
        r = rng.random()
        st = "failed" if r < pf else ("pending" if r < pf + 0.01 else "success")
        if st == "failed": nfail += 1
        if st == "success": last_succ = d
        rid += 1
        amt = f"INR {monthly}" if rng.random() < 0.03 else str(monthly)     # a few amounts arrive as text
        stv = {"success": rng.choice(["success", "success", "success", "SUCCESS", "Success"]),
               "failed": rng.choice(["failed", "failed", "FAILED"]), "pending": "pending"}[st]
        rech.append([f"R{rid:06d}", sid, d.isoformat(), amt, stv, rng.choice(["app", "app", "web", "retail"])])
    recency = (SNAP - last_succ).days if last_succ else None
    z = (-2.2 + 0.40 * calls + 1.00 * (auto == "No") + 0.60 * (pay == "Cash") - 0.085 * min(tenure, 24)
         + 0.70 * nfail + 0.022 * (recency if recency is not None else 40) - 0.040 * hours
         + 1.2 * (calls >= 4 and auto == "No"))
    churned = 1 if rng.random() < 1 / (1 + math.exp(-z)) else 0
    nxt = "" if churned else round(monthly + 4 * hd + 5 * sports + rng.gauss(0, 25), 2)   # known only after the next cycle
    closure = "Yes" if rng.random() < (0.96 if churned else 0.02) else "No"             # logged while a subscriber is leaving
    # ---- raw-data mess
    cv = city if rng.random() < 0.62 else rng.choice(CITY_ALT[city])
    av = auto if rng.random() < 0.7 else {"Yes": rng.choice(["Y", "yes"]), "No": rng.choice(["N", "no"])}[auto]
    agev = "" if rng.random() < 0.04 else age
    payv = "" if rng.random() < 0.05 else pay
    subs.append([sid, cv, plan, tenure, agev, payv, av, addons, monthly, hours, hd, sports, channels, calls, closure, nxt, churned])

for k in rng.sample(range(len(subs)), 6):                # impossible ages
    subs[k][4] = rng.choice([0, -1, 150, 999, 0, 150])
dups = [list(subs[k]) for k in rng.sample(range(len(subs)), 15)]     # exact duplicate subscriber rows
subs = subs + dups
rng.shuffle(subs)
with open(os.path.join(RAW, "subscribers.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["subscriber_id", "city", "plan_id", "tenure_months", "age", "payment_mode", "auto_renew", "add_on_count",
                "monthly_recharge_inr", "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
                "channels_watched", "support_calls_90d", "closure_request_logged", "next_cycle_recharge_inr", "churned"])
    w.writerows(subs)

for k in range(10):                                      # recharge rows that belong to no subscriber
    rid += 1
    rech.append([f"R{rid:06d}", f"TP{9000 + k:05d}", (SNAP - timedelta(days=rng.randint(5, 150))).isoformat(), "499", "success", "app"])
rech += [list(rech[k]) for k in rng.sample(range(len(rech)), 60)]     # exact duplicate recharge rows
rng.shuffle(rech)
with open(os.path.join(RAW, "recharges.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["recharge_id", "subscriber_id", "recharge_date", "amount_inr", "status", "channel"])
    w.writerows(rech)

# ---------------------------------------------------------------- tickets
SUBJ = {
    "billing": ["My recharge of INR {amt} failed but the money was deducted from my {pay}.",
                "I was charged twice for the {mon} recharge, please return the extra amount.",
                "The bill shows an extra add-on pack that I never asked for.",
                "Payment was made yesterday but the subscription is still off.",
                "Auto renew took money from my account but the connection is not active."],
    "signal": ["The picture keeps freezing on every channel since this morning.",
               "There is no signal on my set top box after the rain.",
               "Channels show pixelation every evening and this is the third time I am calling.",
               "Set top box shows error E{n} and nothing plays.",
               "Sound is fine but the screen goes black on sports channels."],
    "plan_change": ["I want to upgrade to the {plan} plan from my next cycle.",
                    "Please remove the add-on pack, I do not use it.",
                    "How can I switch to a cheaper plan?",
                    "Can I get HD channels on my current pack?",
                    "Please add a regional language pack to my plan."],
    "cancellation": ["I want to close my connection from next month.",
                     "Please cancel my subscription, I am shifting abroad.",
                     "I am closing the account because the price is too high.",
                     "I am planning to stop the service, what is the process?",
                     "Kindly disconnect my set top box permanently."],
}
MIXED = {  # real intent first, a second topic mentioned in passing
    "cancellation": "I want to cancel my subscription because the picture keeps freezing.",
    "plan_change": "My last recharge went through fine, now I want to move to the {plan} plan.",
    "billing": "The picture is fine but I was charged twice this month and want a refund.",
    "signal": "I do not want to cancel, but there is no signal since last night.",
}
MONTHS = ["January", "February", "March"]
EXAMPLES = [("billing", "Money was debited for my recharge but the balance did not update."),
            ("billing", "I see two charges for one recharge and need a refund."),
            ("billing", "The bill has an extra add-on pack charge that I did not order."),
            ("billing", "Payment went through yesterday but the connection is still off."),
            ("signal", "The screen shows no signal and the box keeps restarting."),
            ("signal", "Pixelation and freezing on all channels in the evening."),
            ("signal", "The picture goes black on the sports channels."),
            ("plan_change", "I would like to upgrade my pack to the Premium plan."),
            ("plan_change", "Please remove the add-on pack from my plan next month."),
            ("plan_change", "Can I get the HD channels on my current plan?"),
            ("cancellation", "Please close my account, I am moving to another city."),
            ("cancellation", "I want to cancel the subscription and return the box."),
            ("cancellation", "Kindly stop the service and disconnect the connection.")]
tickets = []
for i in range(1, 151):
    cat = rng.choices(list(SUBJ), weights=[34, 28, 22, 16])[0]
    sid = f"TP{rng.randint(1, N):05d}"
    if rng.random() < 0.13:
        t = MIXED[cat]
    else:
        t = rng.choice(SUBJ[cat])
    t = t.format(amt=rng.choice([299, 449, 599, 799, 999]), pay=rng.choice(["UPI account", "card", "bank account"]),
                 mon=rng.choice(MONTHS), n=rng.randint(10, 99), plan=rng.choice(["Premium", "Standard HD", "Premium Plus"]))
    if rng.random() < 0.45:
        t = f"Subscriber ID {sid}. " + t
    if rng.random() < 0.25:
        t += rng.choice([" Please help.", " This is urgent.", " Need a fix immediately.", " Thanks."])
    tickets.append([f"T{i:04d}", sid, t, cat])
for k in (17, 58, 103, 140):                            # unreadable tickets
    tickets[k][2] = "..."
with open(os.path.join(RAW, "tickets.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["ticket_id", "subscriber_id", "text", "true_category"]); w.writerows(tickets)
with open(os.path.join(RAW, "few_shot_examples.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["text", "label"]); w.writerows([[t, c] for c, t in EXAMPLES])

# ---------------------------------------------------------------- policies
POLICIES = {
"recharge_and_refund_policy.txt": (
    "Recharge and Refund Policy. A recharge is marked successful only after the payment gateway confirms the debit and the "
    "subscription is extended. If the amount is debited but the recharge fails, the amount is returned to the original payment "
    "method within 5 working days. Refunds for cash recharges made at retail partners are paid to the subscriber's bank account "
    "after verification, within 10 working days. A recharge made on the wrong subscriber ID can be transferred to the correct ID "
    "only within 24 hours of the payment and only if the amount has not been used. Duplicate recharges for the same cycle are "
    "refunded in full within 7 working days after the subscriber reports them with the payment reference. Recharge amounts are "
    "not refunded once the cycle has started, except for service outages longer than 72 continuous hours, which are credited as "
    "free days. Auto-renew failures are retried automatically twice, 24 hours apart, before the subscription is suspended."),
"plan_change_policy.txt": (
    "Plan Change Policy. A subscriber may upgrade the plan at any time and the new plan starts immediately; the unused balance of "
    "the old plan is adjusted against the new price. A downgrade takes effect from the next billing cycle and can be requested "
    "only once in every 90 days. Add-on packs cost INR 49 per month each and can be added or removed at the start of a cycle. "
    "A subscriber can hold a maximum of 3 add-on packs at a time. Moving from a standard definition plan to an HD plan needs an "
    "HD-capable set top box; the box swap is free for Premium plans and costs INR 250 for all other plans. Plan changes requested "
    "after the 25th of the month are applied from the cycle after next. Regional language packs can be paused for up to 60 days "
    "once a year."),
"retention_offers_policy.txt": (
    "Retention Offers Policy. Retention offers are made only to subscribers whose churn risk band is High or who have requested "
    "closure. A High risk subscriber with a tenure of 12 months or more is eligible for a loyalty discount of 15 percent on the "
    "next three recharges. A High risk subscriber with a tenure below 12 months is eligible for a free add-on pack for 2 months. "
    "A High risk subscriber with 3 or more failed recharges in the last six months receives an auto-renew setup call and a 7 day "
    "grace extension instead of a discount. Only one retention offer can be active on a subscriber at a time, and an offer cannot be "
    "combined with a coupon. Offers are approved by the retention desk and must be logged with the subscriber ID, the offer type "
    "and the reason. A subscriber who accepted an offer in the last 180 days is not eligible for another one."),
"technical_support_policy.txt": (
    "Technical Support Policy. Signal loss and pixelation complaints are first handled by a remote refresh of the set top box, "
    "attempted within 2 hours of the call. If the problem continues, a technician visit is scheduled within 48 hours, or within "
    "24 hours for Premium and Premium Plus subscribers. The first technician visit in a cycle is free; each additional visit in "
    "the same cycle costs INR 150 unless the fault is on the company side. If a fault on the company side lasts longer than 72 "
    "hours, the subscriber is credited for the lost days. A replacement remote costs INR 120 and a replacement cable costs INR 90. "
    "Complaints about app or channel buffering are logged as app issues and answered within 1 working day."),
"cancellation_policy.txt": (
    "Cancellation Policy. A subscriber can request closure through the app, the call centre or a retail partner. Closure takes "
    "effect at the end of the current paid cycle and no refund is paid for the unused days. The retention desk shares any "
    "applicable offer once; the subscriber may decline and the closure then proceeds without further calls. A closed account can "
    "be reopened with the same subscriber ID within 90 days, after any pending balance is cleared. After 90 days the account is "
    "archived and a new connection with a new subscriber ID is needed. The set top box must be returned within 15 days of "
    "closure, otherwise a non-return charge of INR 1,000 applies."),
}
for name, text in POLICIES.items():
    with open(os.path.join(POL, name), "w") as f:
        f.write(text + "\n")

EVAL = [  # question, file that holds the answer, short fact the answer must contain ("" = not answered by any document)
    ("My top-up money was deducted but the recharge did not go through. When will I get it back?", "recharge_and_refund_policy.txt", "5 working days"),
    ("I paid cash at a shop and need my money returned. How long does that take?", "recharge_and_refund_policy.txt", "10 working days"),
    ("I topped up the wrong customer ID by mistake. Can the payment be moved?", "recharge_and_refund_policy.txt", "24 hours"),
    ("What happens if my automatic payment does not go through?", "recharge_and_refund_policy.txt", "twice"),
    ("Can I switch to a cheaper pack right away?", "plan_change_policy.txt", "next billing cycle"),
    ("How many extra channel packs can I keep at once?", "plan_change_policy.txt", "maximum of 3"),
    ("What does it cost to get an HD capable box if I am on a Standard plan?", "plan_change_policy.txt", "INR 250"),
    ("Which discount does a long-term subscriber who is likely to leave get?", "retention_offers_policy.txt", "15 percent"),
    ("Can a customer take two offers back to back?", "retention_offers_policy.txt", "180 days"),
    ("My picture keeps breaking up and freezing. What will the company do first?", "technical_support_policy.txt", "2 hours"),
    ("How soon does an engineer visit a Premium customer's home?", "technical_support_policy.txt", "24 hours"),
    ("What is the fee for not sending the set top box back after closing the account?", "cancellation_policy.txt", "INR 1,000"),
    ("Who won the cricket world cup final?", "", ""),
    ("Give me a recipe for paneer butter masala.", "", ""),
    ("Does the company offer a student discount?", "", ""),
    ("Is international roaming available on the mobile app?", "", ""),
]
with open(os.path.join(RAW, "policy_eval.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["question", "expected_file", "expected_fact"]); w.writerows(EVAL)

print(f"generated: subscribers={len(subs)} recharges_raw={len(rech)} tickets={len(tickets)} policy_files={len(POLICIES)}")
mock_llm.py
An offline stand-in for a hosted chat-completion service. post(url, headers=..., json=payload) has the same call shape as requests.post and returns an object with status_code and .json(). A successful response looks like a hosted one: resp.json()["choices"][0]["message"]["content"] is the text and resp.json()["choices"][0]["finish_reason"] is "stop" or "length". Messages are dictionaries with role and content. The request must carry an Authorization: Bearer <any non-empty text> header and a payload with model and a non-empty messages list; otherwise the mock answers 401 or 400, and a wrong URL gives 404. Every 9th call to post (counting every call, including rejected ones) is answered with status 429 (rate limited); an immediate retry succeeds. Call mock_llm.reset() before every independent run or demonstration so the counter restarts. The marker words at the start of the first (system) message select the behaviour: TICKET CLASSIFIER, TICKET EXTRACTOR, POLICY ASSISTANT or RETENTION BRIEF (anything else gives a plain chat assistant). The mock obeys the same prompt rules a real model rewards: it returns a bare label only if the system message contains the phrase only the label; it takes few-shot examples from lines of the exact form Ticket: <text> newline Label: <label>; it answers from supplied context only if the system message tells it to use only the context. est_tokens(text) is the project-wide token estimator: ceil(number_of_whitespace_separated_words × 1.3).

"""mock_llm.py -- deterministic, offline stand-in for a hosted chat-completion API (no key, no network, no cost).
It mirrors the request/response shape of an OpenRouter-style endpoint, so the same client code can later be pointed at a real one:
    resp = post(URL, headers={"Authorization": "Bearer <any non-empty text>", "Content-Type": "application/json"}, json=payload)
    resp.status_code            -> 200, 400, 401, 404 or 429
    resp.json()["choices"][0]["message"]["content"]      -> the generated text
    resp.json()["choices"][0]["finish_reason"]           -> "stop" or "length"
payload = {"model": "...", "messages": [{"role": "system"|"user"|"assistant", "content": "..."}], "temperature": 0.0, "max_tokens": 300}
A marker in the FIRST (system) message selects the behaviour:
    TICKET CLASSIFIER | TICKET EXTRACTOR | POLICY ASSISTANT | RETENTION BRIEF   (anything else -> a plain chat assistant)"""
import json as _json
import math, re, zlib

URL = "https://openrouter.ai/api/v1/chat/completions"
_state = {"calls": 0}                 # every call to post() counts, including rejected ones


def reset():
    """Restart the call counter. Call once before each independent run so results are reproducible."""
    _state["calls"] = 0


class Response:
    def __init__(self, status_code, body):
        self.status_code, self._body, self.text = status_code, body, _json.dumps(body)

    def json(self):
        return self._body


def est_tokens(text):
    """Project-wide token estimator: ceil(number of whitespace-separated words x 1.3)."""
    return math.ceil(len((text or "").split()) * 1.3)


LABELS = ["billing", "signal", "plan_change", "cancellation"]
KW = {"billing": {"charged", "deducted", "payment", "bill", "refund", "recharge", "money", "amount"},
      "signal": {"signal", "picture", "freezing", "pixelation", "screen", "channels", "box"},
      "plan_change": {"plan", "upgrade", "pack", "switch", "add"},
      "cancellation": {"cancel", "close", "closing", "stop", "disconnect"}}
STOP = {"the", "a", "an", "is", "of", "to", "for", "in", "on", "how", "what", "when", "who", "are", "do", "does", "i", "my", "be",
        "can", "after", "from", "it", "or", "and", "at", "by", "which", "why", "if", "than", "that", "me", "you", "this", "with",
        "was", "but", "not", "no", "have", "has", "am", "your", "please", "help"}


def _words(t):
    return set(re.findall(r"[a-z]+", (t or "").lower()))


def _stems(t):
    return {w[:5] for w in re.findall(r"[a-z]+", (t or "").lower()) if w not in STOP}


def _keyword_label(text):
    w = _words(text)
    for lab in LABELS:                                   # fixed order: billing, signal, plan_change, cancellation
        if KW[lab] & w:
            return lab, sorted(KW[lab] & w)[0]
    return "billing", "the issue"


def _classify(system, user):
    pairs = re.findall(r"Ticket:\s*(.+)\n\s*Label:\s*(\w+)", system)
    uw = _words(user)
    score = {lab: float(len(KW[lab] & uw)) for lab in LABELS}
    first_kw = {lab: (sorted(KW[lab] & uw) or ["the issue"])[0] for lab in LABELS}
    if pairs:                       # few-shot: words seen in the examples of exactly one label add weight to that label
        seen = {}
        for t, l in pairs:
            for w in _words(t) - STOP:
                seen.setdefault(w, set()).add(l)
        for w in uw - STOP:
            if w in seen and len(seen[w]) == 1:
                score[next(iter(seen[w]))] = score.get(next(iter(seen[w])), 0) + 2.0
    best = max(LABELS, key=lambda lab: (score[lab], -LABELS.index(lab)))      # ties go to the earlier label in LABELS
    lab = best if score[best] > 0 else "billing"
    if re.search(r"only the label", system, re.I):
        return lab
    return f"This looks like a {lab.replace('_', ' ')} ticket because the customer mentions {first_kw[lab]}."


def _extract(msgs):
    user_msgs = [m["content"] for m in msgs if m["role"] == "user"]
    ticket = user_msgs[0]
    retry = any(c.startswith("VALIDATION ERROR") for c in user_msgs[1:])
    if ticket.strip() in ("", "..."):
        return "I am unable to extract anything from this ticket."
    sid = re.search(r"TP\d{5}", ticket)
    cat, _ = _keyword_label(ticket)
    low = ticket.lower()
    urgency = 5 if re.search(r"urgent|immediately|third time", low) else (4 if re.search(r"no signal|freezing|not active|still off", low) else 2)
    rec = {"subscriber_id": sid.group(0) if sid else None, "category": cat, "urgency": urgency,
           "wants_refund": bool(re.search(r"refund|money|deduct|charged twice|extra amount", low))}
    g = 99 if retry else zlib.crc32(ticket.encode()) % 12          # first attempt: three kinds of slip, chosen by the ticket text
    if g == 0:
        rec["urgency"] = 7                                          # outside the allowed 1-5 range
    elif g == 1:
        rec["category"] = "Billing Issue"                           # outside the allowed category list
    elif g == 2:
        return "Sure! Here is the extracted record: " + _json.dumps(rec).replace('"', "'")   # not valid JSON
    return _json.dumps(rec)


PARAPHRASE = [(r"top-?up|topped up|top up", "recharge"), (r"\bmoney\b", "amount"), (r"\bdeducted\b", "debited"),
              (r"\bback to back\b", "another"), (r"\bget it back\b", "returned"), (r"\bcheaper\b", "downgrade"),
              (r"\bextra channel packs\b", "add-on packs"), (r"\bat once\b", "at a time"), (r"\bkeep\b", "hold"), (r"\bcustomers?\b", "subscriber"), (r"long-term", "tenure"),
              (r"likely to leave", "High risk"), (r"breaking up|freezing", "pixelation"), (r"\bpicture\b", "signal")]


def _paraphrase(question):
    """A small paraphrase table: lets the mock match a question to a policy sentence worded differently, as a real model would."""
    for pat, rep in PARAPHRASE:
        question = re.sub(pat, rep, question, flags=re.I)
    return question


def _policy(system, user):
    grounded = re.search(r"\bonly\b", system, re.I) and re.search(r"context", system, re.I)
    m = re.search(r"CONTEXT:\s*(.*?)\s*QUESTION:\s*(.*)", user, re.S)
    context, question = (m.group(1), m.group(2)) if m else ("", user)
    if not grounded:                                                # no grounding instruction: confident invention
        return "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."
    sents = [s.strip() for s in re.split(r"(?<=[.])\s+", re.sub(r"\[[^\]]*\.txt\]", " ", context)) if s.strip()]
    qs = _stems(_paraphrase(question))
    df = {q: sum(q in _stems(s) for s in sents) for q in qs}
    best, best_score = None, 0.0
    for s in sents:
        sc = sum(1.0 / df[q] for q in qs & _stems(s))
        if sc > best_score:
            best, best_score = s, sc
    if best is None or best_score < 1.0:
        return "I don't have enough information to answer that."
    return best


def _brief(user):
    facts = dict(re.findall(r"^(\w+):[ \t]*(\S.*)$", user.split("POLICY CONTEXT:")[0], re.M))
    ctx = user.split("POLICY CONTEXT:")[-1]
    blocks = re.split(r"(?=\[[^\]]+\.txt\])", ctx)
    band, ten, nf = facts.get("risk_band", ""), int(facts.get("tenure_months", "0")), int(facts.get("failed_recharges_6m", "0"))

    def find(phrase):
        for b in blocks:
            if phrase in b:
                m = re.match(r"\[([^\]]+\.txt)\]", b.strip())
                return m.group(1) if m else "unknown"
        return None
    rules = []
    if band == "High" and nf >= 3:
        rules = [("auto-renew setup call", "Offer an auto-renew setup call and a 7 day grace extension.")]
    elif band == "High" and ten >= 12:
        rules = [("loyalty discount of 15 percent", "Offer a loyalty discount of 15 percent on the next three recharges.")]
    elif band == "High":
        rules = [("free add-on pack for 2 months", "Offer a free add-on pack for 2 months.")]
    else:
        rules = [("made only to subscribers whose churn risk band is High", "No retention offer applies; keep monitoring the account.")]
    action, src = "No supporting policy found in the retrieved context.", "none"
    for phrase, text in rules:
        s = find(phrase)
        if s:
            action, src = text, s
    return _json.dumps({"subscriber_id": facts.get("subscriber_id"), "risk_band": band, "recommended_action": action, "policy_source": src})


def _generic(msgs):
    last = msgs[-1]["content"]
    if re.search(r"what is my name", last, re.I):
        for m in msgs[:-1]:
            hit = re.search(r"my name is (\w+)", m["content"], re.I)
            if hit:
                return f"Your name is {hit.group(1)}."
        return "I do not know your name."
    return "I am a mock assistant. I can classify tickets, extract ticket fields, answer policy questions and write retention briefs."


def _behave(msgs):
    system = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
    user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    if "TICKET CLASSIFIER" in system:
        return _classify(system, user)
    if "TICKET EXTRACTOR" in system:
        return _extract(msgs)
    if "POLICY ASSISTANT" in system:
        return _policy(system, user)
    if "RETENTION BRIEF" in system:
        return _brief(user)
    return _generic(msgs)


def post(url, headers=None, json=None, timeout=None):
    """Same call shape as requests.post(url, headers=..., json=..., timeout=...)."""
    _state["calls"] += 1
    if url != URL:
        return Response(404, {"error": {"message": "Not Found"}})
    auth = (headers or {}).get("Authorization", "")
    if not auth.startswith("Bearer ") or len(auth) <= len("Bearer "):
        return Response(401, {"error": {"message": "Missing or invalid Authorization header"}})
    if not isinstance(json, dict) or "model" not in json or not json.get("messages"):
        return Response(400, {"error": {"message": "Request needs 'model' and a non-empty 'messages' list"}})
    if _state["calls"] % 9 == 0:                                    # every 9th call is rate limited; an immediate retry succeeds
        return Response(429, {"error": {"message": "Rate limit exceeded"}})
    content = _behave(json["messages"])
    finish, cap = "stop", json.get("max_tokens")
    if cap is not None and est_tokens(content) > cap:
        content, finish = " ".join(content.split()[:max(1, int(cap / 1.3))]), "length"
    return Response(200, {"model": json["model"],
                          "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
                          "usage": {"prompt_tokens": sum(est_tokens(m["content"]) for m in json["messages"]),
                                    "completion_tokens": est_tokens(content)}})
Data dictionary
subscribers.csv (one row per subscriber, plus 15 duplicate rows; 2,400 distinct subscriber_id) and recharges.csv (one row per monthly recharge attempt, October 2025 to March 2026) describe the observation window that ends on 2026-03-31. The churn label covers April 2026.

Column	Meaning	Known when
subscriber_id	TP00001 to TP02400	always
city, plan_id, payment_mode, auto_renew	home city; plan (see plans.csv); how the subscriber usually pays (UPI, Card, NetBanking, Cash); whether auto-renew is switched on	on or before 2026-03-31
tenure_months, age, add_on_count	months since joining; age in years; add-on packs held (INR 49 each per month)	on or before 2026-03-31
monthly_recharge_inr	plan price plus add-on packs	on or before 2026-03-31
hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched	average weekly viewing behaviour in the window	on or before 2026-03-31
support_calls_90d	calls to the support desk in the last 90 days of the window	on or before 2026-03-31
closure_request_logged	Yes if a closure request was logged on the account	recorded while the subscriber is leaving, in the label window
next_cycle_recharge_inr	amount actually recharged in the next cycle (blank if the subscriber left)	known only after the next cycle completes
churned	1 if the subscriber cancelled in April 2026, else 0	the label
recharges.csv: recharge_id, subscriber_id, recharge_date, amount_inr, status (success / failed / pending, in mixed spellings), channel. tickets.csv: ticket_id, subscriber_id, text, true_category with categories billing, signal, plan_change, cancellation (four tickets contain only ... and are unreadable). few_shot_examples.csv: 13 labelled example tickets for prompting. policy_eval.csv: 16 questions, the policy file that answers each (blank for the four that no policy answers) and a short fact the correct answer must contain.

Required Repository Contents
The folder layout is yours to choose, except that these paths must exist exactly as written after your README's Reproduce commands have run:

Path	Produced in
generate_data.py, mock_llm.py (unmodified), requirements.txt, .gitignore, README.md	repository root
data/clean/subscribers.csv, data/clean/recharges.csv, data/clean/plans.csv	Part A
data/tataplay.db (SQLite, tables subscribers, recharges, plans), sql/queries.sql	Part A
outputs/churn_model.joblib, outputs/test_scores.csv	Part B
outputs/segments.csv, outputs/retention_priority.csv	Part C
outputs/ticket_classification.csv, outputs/ticket_extractions.jsonl, outputs/rag_eval.csv, outputs/retention_briefs.jsonl	Part D
README.md must contain these top-level sections, in order: Overview, Reproduce (numbered shell commands, from python -m venv to the last script), Part A, Part B, Part C, Part D, Limitations and Next Steps. Every number the tasks below ask you to "report" goes into the matching Part section as a table or short list.

Part A — Data Foundation: Audit, Clean, Store, Query (16 marks)
Everything downstream trusts this Part. The raw exports contain duplicates, inconsistent spellings, impossible values and text where numbers belong. This Part produces the clean tables and the SQLite database that Parts B, C and D read. Clean the data in pandas; do not fill missing values in this Part (imputation belongs inside the Part B pipeline, after the split, so that no test row can influence it).

Tasks

Set up and generate (2 marks). Create a virtual environment, install the allowed libraries, write requirements.txt with pip freeze, and create a .gitignore that lists at least .env, the virtual-environment folder and __pycache__/. Run python generate_data.py; the last line it prints must match the line above. Commit the two supplied files unmodified.
Audit the raw tables (3 marks). For subscribers.csv and recharges.csv report shape, data types, and the missing-value count and percentage of every column. Then report these figures. Reference (exact): subscribers — 2,415 rows, 15 exact duplicate rows, 2,400 distinct subscriber_id, 99 blank age, 6 age values outside 10–100, 116 blank payment_mode, 22 distinct raw city spellings, 6 distinct raw auto_renew spellings, 516 blank next_cycle_recharge_inr; recharges — 13,055 rows, 60 exact duplicate rows, 12,995 distinct recharge_id, 366 amount_inr values that are not plain numbers, 6 distinct raw status spellings, 10 rows whose subscriber_id does not exist in subscribers.csv.
Clean subscribers (3 marks). Remove exact duplicate rows (2,400 remain). Standardise city to exactly seven cities: trim spaces, ignore case, and map Bangalore to Bengaluru, Bombay to Mumbai, Madras to Chennai, Calcutta to Kolkata, New Delhi to Delhi and Hyd to Hyderabad. Map auto_renew to Yes / No. Turn every age outside 10–100 into a missing value. Reference (exact): Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156; auto_renew No 1,355 / Yes 1,045; 104 missing age and 114 missing payment_mode remain; 514 churned subscribers (21.42%).
Clean recharges (3 marks). Remove exact duplicate rows, then remove rows whose subscriber does not exist (12,985 remain). Lower-case status. Convert amount_inr to numbers; where it cannot be converted (text such as INR 498), rebuild it as that subscriber's monthly_recharge_inr. Parse recharge_date as a date. Document in the README every rule and how many values or rows it changed. Save the three clean tables as data/clean/subscribers.csv, data/clean/recharges.csv and data/clean/plans.csv (plans is copied unchanged). Reference (exact): 364 amounts rebuilt; status success 11,442, failed 1,422, pending 121; total successful recharge amount INR 6,457,573.
Store and query (5 marks). Write the three clean tables to data/tataplay.db (sqlite3 with DataFrame.to_sql) and put these four queries in sql/queries.sql, running them from Python. Use only successful recharges unless a task says otherwise.
Q1 — revenue by plan. INNER JOIN recharges, subscribers and plans; per plan_name report SUM and AVG of amount_inr and COUNT(DISTINCT subscriber_id), ordered by revenue. Reference (exact): Premium 1,471,199 / 860.35 / 339; Standard 1,323,622 / 492.60 / 559; Standard HD 1,283,471 / 645.61 / 407; Premium Plus 1,262,398 / 1,075.30 / 228; Basic 782,554 / 326.61 / 493; Basic Lite 334,329 / 224.83 / 298. Confirm one row of this result with a pandas groupby.
Q2 — subscribers who never successfully recharged. LEFT JOIN subscribers to their successful recharges and keep rows where the recharge key IS NULL. Reference (exact): 76 subscribers, of whom 68 have tenure_months = 0. Explain in two sentences why an INNER JOIN would silently hide these 76.
Q3 — ranking within a city. Total the successful recharge amount per subscriber, then in one query show RANK(), DENSE_RANK() and ROW_NUMBER() side by side, each OVER (PARTITION BY city ORDER BY total DESC) (break ROW_NUMBER ties by subscriber_id). Report, per city, how many subscribers have RANK() = 1, and for Kolkata the first four rows. Reference (exact): subscribers with rank 1 — Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4, while ROW_NUMBER() = 1 is always exactly 1 per city. Kolkata's first four rows: TP00074 (6,876; ranks 1 / 1 / 1), TP00917 (6,876; 1 / 1 / 2), TP00143 (6,582; 3 / 2 / 3), TP01355 (6,582; 3 / 2 / 4). State in one sentence which function you would use for "the top spender per city" and why the other two would give a wrong list.
Q4 — running total. For subscriber TP00010 list each successful recharge with a running total, SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id). Reference (exact): 5 rows; the running total ends at 2,490.
Acceptance criteria (Part A is complete when…)

The audit figures, the cleaned counts and the four query results match the references exactly.
data/clean/*.csv and data/tataplay.db exist; no missing value was filled in Part A, and the README says so and says why.
sql/queries.sql holds the four queries and the README shows their results.
Part B — Churn Prediction You Can Trust (28 marks)
The retention desk wants to know which subscribers will cancel in April 2026 so it can act before they do. This Part consumes data/clean/subscribers.csv and data/clean/recharges.csv from Part A. Its test-set scores feed Part C's revenue-at-risk list, and its saved model is used in Part D's retention briefs.

Tasks

Frame the problem (2 marks). In the README answer the five framing questions in a table: what decision the prediction drives, who acts and what they do differently, the exact target column, whether the target is a number, a category or absent, and what a wrong prediction costs. Use these costs: missing a subscriber who then leaves costs INR 1,200 (lost revenue), offering a retention deal to a subscriber who would have stayed costs INR 300. Report the class balance (reference: 514 of 2,400, 21.42%).
Build the modelling table, split, and find the leakage (5 marks). (a) Join to each subscriber three recharge features computed from the clean recharges as of 2026-03-31: n_success_6m (number of successful recharges), n_failed_6m (number of failed recharges) and recency_days (days from 2026-03-31 to the last successful recharge; missing if there is none). Subscribers with no recharge rows get 0 for both counts. Reference: recency_days is missing for 76 subscribers. The twelve numeric features are tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days; the four categorical features are city, plan_id, payment_mode, auto_renew. (b) Split three ways with train_test_split: first hold out 20% as the test set (test_size=0.2, stratify=y, random_state=42), then split the rest into train and validation (test_size=0.25, stratify=…, random_state=42). Reference (exact): 1,440 / 480 / 480 rows with 308 / 103 / 103 churners. State in one sentence what each of the three sets is for and when the test set may be used. (c) Using the data dictionary's Known when column, name every column that would not exist at prediction time and must not be a feature (closure_request_logged, next_cycle_recharge_inr). Prove the damage: train a RandomForestClassifier(n_estimators=100, random_state=42) once with those two columns added to the features and once without, and report accuracy and the churn-class F1 on the validation set. Treat closure_request_logged as a categorical column and next_cycle_recharge_inr as a numeric one, leave its blanks missing and let the same median imputer inside the pipeline handle them (filling the blanks with 0 would turn the column into a perfect label and give 1.000, which is not the experiment). Reference: with leakage accuracy 0.983 and F1 0.961; without, accuracy about 0.82 and F1 about 0.51 (tolerance ±0.03). Explain in two sentences why the leaky score is not a model you could ship.
Preprocess without leakage (3 marks). Build one ColumnTransformer: numeric columns get SimpleImputer(strategy="median") then StandardScaler; categorical columns get SimpleImputer(strategy="most_frequent") then OneHotEncoder(handle_unknown="ignore"). Fit it on the training rows only; every later model is a Pipeline that contains it. Report the number of output columns, the median age the imputer learned, and the mean of tenure_months learned by the scaler next to the full-data mean, with one sentence on why they differ. Confirm in code that no missing value remains after the transform. Reference: 31 output columns; learned median age 38.0; scaler mean tenure 22.65 versus full-data mean 22.46.
Baseline, simple models, and overfitting (4 marks). On the validation set report: the majority-class baseline (always "stays"): accuracy and churn-class F1 (reference: 0.785 and 0); a LogisticRegression(max_iter=1000) pipeline: accuracy, precision, recall, F1 of the churn class (reference: 0.833 / 0.646 / 0.495 / 0.560, tolerance ±0.03); an unrestricted DecisionTreeClassifier(random_state=42) and a default RandomForestClassifier(n_estimators=100, random_state=42), each with training accuracy next to validation F1 (reference: both train accuracy 1.000; validation F1 about 0.46 and 0.51). Then sweep the decision tree's max_depth from 1 to 10 and tabulate training accuracy and validation churn-class F1. Reference (tolerance ±0.03): training accuracy rises from 0.815 at depth 1 to 0.957 at depth 10; validation F1 is best at depth 6 (about 0.545; any depth from 5 to 7 is acceptable) and falls to about 0.44 at depth 10. Explain in two sentences what the widening gap shows and why a greedy tree overfits.
Tune with cross-validation (4 marks). Use StratifiedKFold(n_splits=5, shuffle=True, random_state=42) and GridSearchCV(..., scoring="f1") on the training rows only. Tune the logistic-regression pipeline over C ∈ {0.01, 0.1, 1, 10, 100}. Tune the random-forest pipeline (random_state=42) over n_estimators ∈ {50, 100, 150}, max_depth ∈ {3, 4, 5, 6, 8} and max_features ∈ {3, 4, 5}. Report the number of combinations (45) and the number of model fits behind the scenes (225), the best parameters, and the best mean cross-validated F1 and its standard deviation for each. Reference (tolerance ±0.03 on the F1 values; the parameter sets may differ slightly): logistic regression best C=100 with CV F1 0.507 (std 0.035; every C ≥ 0.1 is within 0.01 of the best); random forest best max_depth=8, max_features=5, n_estimators=100 with CV F1 0.434 (std 0.060). Say which model is more consistent across folds and why that matters.
Choose the alert threshold by cost, then evaluate once on the test set (6 marks). For each tuned model, take the churn probabilities from predict_proba on the validation set and try every threshold from 0.10 to 0.90 in steps of 0.05; the cost of a threshold is 1,200 × (missed churners) + 300 × (needless offers). Pick the cheapest threshold per model on the validation set (reference: random forest 0.30, validation cost INR 51,900; logistic regression 0.20, INR 56,400. The validation cost curve is nearly flat, so on another library build your cost-optimal thresholds can differ from these by up to ±0.10 and your validation costs by about ±INR 5,000; that is accepted, but the threshold you use must be the cheapest one on your own validation curve — a threshold copied from this brief, picked from the test set, or the default 0.5 can fail the bars below). Then, only now, apply each model with its chosen threshold to the test set and report the four counts (true negatives, false positives, false negatives, true positives), precision, recall, F1 and total cost, and compare with two reference policies: no action (cost = 1,200 × test churners = INR 123,600) and offering everybody (INR 113,100). Reference (tolerance: counts ±15%): random forest — 311 / 66 / 29 / 74, precision 0.529, recall 0.718, F1 0.609, cost INR 54,600; logistic regression — 275 / 102 / 17 / 86, precision 0.457, recall 0.835, F1 0.591, cost INR 51,000. Select one model using the validation cost, not the test result, and justify the choice in three to five sentences that weigh accuracy against how easily the model can be explained to the retention desk. The selected model must, on the test set, cost no more than 60% of the no-action cost (INR 74,160), reach recall of at least 0.55 and F1 of at least 0.50. (With the reference setup the selected model's recall is 0.718, F1 0.609 and cost 44% of the no-action cost, so there is headroom.)
Explain, persist and score (4 marks). (a) Report the five most important features of your best random forest (feature_importances_, with the names the pipeline's get_feature_names_out() gives) and the sign of the logistic-regression coefficient of at least three features, each with a one-line business reading. Reference: support_calls_90d is the most important random-forest feature (about 0.20), with recency_days and tenure_months next (about 0.09 and 0.08); logistic regression signs: support_calls_90d positive (about +1.07), tenure_months negative (about −0.51), n_failed_6m positive (about +0.21). (b) Save the selected pipeline with joblib.dump to outputs/churn_model.joblib, reload it with joblib.load, and show that it reproduces the original test predictions exactly. (c) Write outputs/test_scores.csv with one row per test subscriber (480 rows) and columns subscriber_id, churn_probability, churned. (d) State in the README that no imputer, scaler, encoder or threshold search saw test rows, and show the order in which the training, validation and test sets were used.
Acceptance criteria (Part B is complete when…)

Class balance, feature counts, split sizes, learned preprocessing statistics, grid sizes and the baseline figures match the references within the stated tolerances.
The two leakage columns are excluded from every model, the leakage experiment is reported, and no imputer, scaler, encoder or threshold search saw test rows (the README states this explicitly and shows the order in which the sets were used).
Both grid searches use the stated grids and fold settings and report mean and standard deviation of the cross-validated F1.
The selected model meets the three test-set bars of task 6, and outputs/churn_model.joblib and outputs/test_scores.csv exist with the stated columns.
Part C — Segments, Spend Model and Revenue at Risk (18 marks)
Not every subscriber needs the same treatment, and not every at-risk subscriber is worth the same. This Part reads data/clean/subscribers.csv (Part A) and outputs/test_scores.csv (Part B). Its segment file and its priority list are used in Part D.

Tasks

Cluster with K-means (5 marks). Use the three columns tenure_months, hours_watched_per_week and monthly_recharge_inr of all 2,400 clean subscribers and standardise them with StandardScaler. For every K from 2 to 8 fit KMeans(n_clusters=K, n_init=10, random_state=42) and record the inertia and the silhouette score. Present the table, read the elbow, and choose the final K from {3, 4, 5} using the elbow, the silhouette scores and business interpretability. Reference (tolerance ±5% on inertia, ±0.03 on silhouette): K=2: 3728.2 / 0.420; K=3: 2813.0 / 0.346; K=4: 2193.9 / 0.340; K=5: 1781.1 / 0.343; K=6: 1502.5 / 0.344; K=7: 1292.8 / 0.364; K=8: 1191.4 / 0.336. Explain in two or three sentences why K=8 always has lower inertia than K=2, why K=2 has the best silhouette here, and why neither fact alone picks K.
Profile, name and assign (4 marks). For the chosen K report each segment's size and its mean tenure, weekly hours, monthly recharge and churn rate (the label is used only to describe segments, never to build them). Give each segment a business name and one recommended action; mark as Premium the segment with the highest mean monthly recharge and as At-Risk the segment with the highest churn rate; remind the reader that cluster numbers are only labels with no order. Reference for K=4 (numbering may differ): sizes about 593 / 543 / 480 / 784; the 784-subscriber segment has mean tenure about 6.3 months and churn about 33% (At-Risk); the 480-subscriber segment has mean monthly recharge about INR 942 and churn about 11% (Premium). Then assign a new subscriber (tenure 4 months, 15 hours per week, monthly recharge INR 520) by hand: scale it with the fitted scaler, compute the Euclidean distance to every centroid, take the nearest, and confirm that kmeans.predict agrees. Reference, which depends on the K you chose: for K=4 the nearest centroid is the At-Risk segment, at distance about 0.15 (the next nearest is about 1.7); for K=3 it is also the At-Risk segment (the 1,032-subscriber segment, churn about 32%), at distance about 0.38 (the next nearest is about 1.9); for K=5 it is the 498-subscriber segment (mean tenure about 10.4 months, mean monthly recharge about INR 656, churn about 27.5%) at distance about 0.78, with the At-Risk segment (563 subscribers, churn about 35%) second at about 0.82. Whichever K you chose, what is graded is that your hand computation is correct and that its nearest centroid agrees with kmeans.predict. Write outputs/segments.csv with columns subscriber_id, segment_id, segment_name for all 2,400 subscribers.
Collinearity, and a spend model with Ridge and Lasso (7 marks). (a) Show the correlation matrix of hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched and list every pair with absolute correlation above 0.9. Reference: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921 (sports–channels 0.891 is below the line). (b) Using only subscribers with churned = 0, predict next_cycle_recharge_inr from the seven features monthly_recharge_inr, tenure_months, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d. Split with train_test_split(test_size=0.2, random_state=42) (reference: 1,508 train, 378 test rows). Fit three pipelines, each StandardScaler then the model: LinearRegression, Ridge and Lasso(max_iter=10000); choose each regularised model's alpha with GridSearchCV(cv=5, scoring="r2") over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100} on the training rows. Report best alpha, cross-validated R², and test R², MAE and RMSE for all three. Reference: test R² about 0.993 for all three (MAE about 20, RMSE about 25); Ridge best alpha 0.01, Lasso best alpha 0.1. (c) Lasso removes features: report which coefficients are exactly zero (reference: tenure_months, hours_watched_per_week, channels_watched) and explain in two sentences why a correlated, redundant feature is the one Lasso drops. (d) Stability experiment. Take five random 80% subsamples of the training rows (X_train.sample(frac=0.8, random_state=k) for k = 0 to 4), refit a StandardScaler + LinearRegression pipeline and a StandardScaler + Ridge(alpha=30) pipeline on each, and report the population standard deviation (np.std, ddof=0) across the five fits of the pipeline's coefficient of hours_watched_per_week (the coefficient on standardised data). Reference: about 1.95 for linear regression versus about 0.90 for Ridge (with the sample standard deviation, ddof=1, about 2.17 versus 1.00 — also accepted if you say which you used). The Ridge figure must be clearly smaller. Explain what this says about trusting individual coefficients when features are correlated.
Revenue at risk (2 marks). For the 480 test subscribers of Part B, predict next-cycle recharge with your best Ridge pipeline (for every test subscriber, including those who left) and compute revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr. Write the 15 subscribers with the highest revenue at risk to outputs/retention_priority.csv with columns subscriber_id, churn_probability, predicted_next_recharge_inr, revenue_at_risk_inr, segment_name, churned; report the sum of their revenue at risk and how many of them actually churned. Reference (depends on your model choice): with the reference random forest, 12 of the 15 churned, and the same count with logistic regression; at least 9 of the 15 must have churned (the base rate is 21%). Add one sentence in the README that this list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
Acceptance criteria (Part C is complete when…)

The K-means table, chosen-K profile and new-subscriber assignment match the references within tolerance (for the assignment: the per-K reference in task 2 — At-Risk at distance about 0.15 for K=4), and the assignment is done by hand and agrees with predict.
The correlation pairs, the three regression results, the Lasso zero coefficients and the stability comparison are reported and match the references within tolerance.
outputs/segments.csv (2,400 rows) and outputs/retention_priority.csv (15 rows) exist with the stated columns, and the priority list meets the "at least 9 churned" bar.
Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs (38 marks)
The support desk handles free-text tickets and policy questions, and the retention desk needs a written brief for each at-risk subscriber. In this Part you build the language-model side of the Copilot around the supplied offline mock_llm.py, using LangChain's prompt templates and parsers, Pydantic validation and a ChromaDB vector store. Task 5 reads the database (Part A), the saved model (Part B) and the priority list and segments (Part C).

Tasks

A reliable client for the chat API (6 marks). Write llm_client.py with a function call_llm(messages, temperature=0.0, max_tokens=300) that: builds the Authorization: Bearer … and Content-Type headers; builds the payload (model "openai/gpt-4o-mini", messages, temperature, max_tokens); calls mock_llm.post(mock_llm.URL, headers=…, json=…) by default; checks status_code (return the text only on 200); retries on 429 only, at most 3 retries, waiting BASE_DELAY × 2**n seconds before retry number n (n = 0, 1, 2; BASE_DELAY = 0.05); raises a clear error without retrying for 400, 401 and 404; and notes when finish_reason is "length". A real endpoint must be reachable by configuration alone: when an environment variable LLM_MODE=live is set, the same function uses requests.post against the real URL with the key read from the environment (no live call is made during grading, but the existence of the switch and its README note are checked; the code must never contain a key); document it in the README. Write a docstring for every function. Then show in the README, calling mock_llm.reset() before each: (a) a request with no Authorization header gives 401 and a request to a wrong URL gives 404 (reference: 401 and 404); (b) a request with max_tokens=3 returns finish_reason "length"; (c) the model has no memory: asking "What is my name?" alone gets "I do not know your name.", while sending the earlier turn "My name is Asha." plus an assistant reply in the same messages list gets "Your name is Asha."; (d) after a reset, 30 simple calls in a loop trigger exactly 3 rate-limited responses that your retry recovers from, using 33 calls to post in total.
Prompt design and few-shot classification (6 marks). Build the classifier with ChatPromptTemplate.from_messages and the pipe operator: prompt | your_function | StrOutputParser(), where your_function is a plain Python function that receives the prompt value (use .to_messages(); each message has .type — system, human or ai — and .content), calls call_llm and returns the text. Run the 146 readable tickets of tickets.csv (drop the four ... tickets) through three system prompts, calling mock_llm.reset() before each run: weak (TICKET CLASSIFIER. Classify the ticket.); strong zero-shot (marker TICKET CLASSIFIER, a role, the task, exactly the four allowed labels, the instruction to respond with only the label, and a constraint not to create new labels); few-shot (the strong prompt plus the 13 examples from few_shot_examples.csv in the exact format the mock reads). Report, per prompt, how many outputs are one of the four valid labels and the accuracy against true_category, and the number of rate-limited calls your client recovered from. Reference (exact): weak 0 of 146 valid labels; zero-shot 146 valid and 123 correct (84.25%); few-shot 146 valid and 142 correct (97.26%); 18 recovered rate limits per run. Write outputs/ticket_classification.csv (ticket_id, true_category, zero_shot, few_shot). Show the four tickets that few-shot still gets wrong, name what they have in common (reference: each mentions two intents) and propose in two sentences how you would fix them. Say in two sentences when chain-of-thought prompting would be worth its extra token cost and why it is not needed here.
Validated structured extraction with retry and graceful failure (8 marks). Define a Pydantic model TicketRecord with subscriber_id (optional string), category (a Literal of billing, signal, plan_change, cancellation, other), urgency (integer constrained with Field(ge=1, le=5)) and wants_refund (boolean). Show with three hand-made inputs what Pydantic does: a string "3" for urgency is converted to the integer 3, urgency=9 raises ValidationError, and category="refund" raises ValidationError — and print which field and error type each reported. Build the chain with PydanticOutputParser(pydantic_object=TicketRecord): a system message that starts with TICKET EXTRACTOR and embeds parser.get_format_instructions() (insert it with the prompt's partial method), a human message that is exactly the ticket text and nothing else (no prefix such as Ticket: and no suffix — the mock's exact counts below depend on the exact text), then your function, then the parser. Process all 150 tickets of tickets.csv in file order after mock_llm.reset(). When parsing fails (the parser raises an exception — langchain_core.exceptions.OutputParserException in current releases), retry up to 2 times, each time appending the model's bad reply as an assistant message and a user message that starts with VALIDATION ERROR: followed by the error text, so that the model can correct itself. A ticket that still fails after the retries must not crash the run: record it with status manual_review and carry on. Write outputs/ticket_extractions.jsonl (one line per ticket: ticket_id, status, attempts, and the record via model_dump_json() or null). Report the outcome counts, the kinds of first-attempt failure, and what the pipeline would do in production with manual_review tickets. Reference (exact): 118 tickets valid on the first attempt, 28 valid after one retry, 4 manual_review (the four ... tickets); 32 first-attempt failures in total — 16 where the reply is not valid JSON (12 wrapped in chatty prose and 4 unreadable tickets) and 16 where it is valid JSON that breaks the schema (6 with urgency 7, 10 with a category outside the list); 23 rate-limited responses recovered; among the 146 valid records, 31 have wants_refund true and 75 have a null subscriber_id.
Retrieval-augmented policy assistant (10 marks). (a) Chunk. Write chunk_text(text, size=400, overlap=60): chunks start at positions 0, 340, 680, … (every size − overlap characters), each is text[start:start+size], and a start position is used only while start + overlap < len(text) (so no chunk consists only of text already covered by the previous one). Apply it to the five files in data/policies/. Reference (exact): 13 chunks — cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2. (b) Embed and store. Use chromadb.Client() (in memory), a collection with cosine distance (Chroma's generic default is squared L2, and the default can depend on the embedding function and library version, so set cosine explicitly — for example metadata={"hnsw:space": "cosine"} or configuration={"hnsw": {"space": "cosine"}} — and report similarity as 1 − distance), the embedding function embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2") (if PyTorch 2.6 or newer cannot be installed on your machine, for example on an Intel Mac, you may use Chroma's built-in embedding_functions.ONNXMiniLM_L6_V2() instead: it runs the same model without PyTorch and reproduces every reference below; state in the README which of the two you used), unique chunk ids and metadata {source, chunk}. Write retrieve(query, k=3) returning source, similarity and text. (c) Evaluate retrieval on the 16 questions of policy_eval.csv: for the 12 answerable ones report how many have the correct file among the top 3 and how many have the top-1 file correct; report the range of the top-1 similarity for the 12 answerable questions and for the 4 unanswerable ones; and report a keyword baseline (lower-case words re.findall(r"[a-z]+", …) minus the set mock_llm.STOP, count the words each policy file shares with the question, pick the file with the most shared words, ties to the alphabetically first file) with its top-1 accuracy. Reference (tolerance ±0.05 on similarities, ±1 on the baseline count): top-3 file hits 12 of 12 and top-1 file 12 of 12; answerable top-1 similarity 0.334 to 0.637 (mean about 0.51); unanswerable 0.069, −0.047, 0.295, 0.304; keyword baseline top-1 correct 9 of 12. Explain in two sentences why meaning-based search beats keyword matching on these questions, and which of the four unanswerable questions comes closest to being mistaken for an answerable one and why. (d) Calibrate and ground. From the two similarity ranges choose a rejection threshold (a midpoint between the lowest answerable and the highest unanswerable top-1 similarity is fine; reference: about 0.32) and say honestly how much margin it has (the window between the two ranges is only about 0.03 wide, so a different embedding build could move a borderline question; if a result flips, report it rather than hiding it). Write answer(question): if the best similarity is below the threshold return exactly I don't have enough information to answer that. without calling the model; otherwise send two messages — a system message that starts with POLICY ASSISTANT and tells the model to answer using only the context below and to say it does not have enough information otherwise, and a user message of exactly the form CONTEXT: newline, the three chunks each preceded by [<file name>] on its own line and separated by blank lines, newline QUESTION: newline, the question — and return the answer and the sources. When a chunk boundary cuts a sentence, the mock may return a fragment with stray line breaks; check that the expected fact is present rather than expecting a clean sentence. Run all 16 questions with the grounded prompt and with an ungrounded prompt (system message POLICY ASSISTANT. Answer the question., no threshold). Write outputs/rag_eval.csv (question, expected_file, top1_source, top1_similarity, hit_at_3, grounded_answer, ungrounded_answer). Reference (exact for the mock): 12 of 12 grounded answers contain the expected fact; 4 of 4 unanswerable questions get the fallback sentence; with the ungrounded prompt every question receives the same confident invented answer. (e) Chunk size matters. Rebuild the collection with size=200, overlap=30 and, for the 12 answerable questions, report the chunk count, how many of the 12 correct facts appear in the top-3 chunks, and how many grounded answers contain the expected fact. Reference (exact for chunk count and mock answers): 25 chunks; the expected fact is in the top-3 chunks for 11 of 12 questions (400/60: 12 of 12); 8 of 12 grounded answers contain it (400/60: 12 of 12). Explain in two sentences why smaller chunks lost information.
The Retention Copilot (8 marks). Write copilot.py with build_brief(subscriber_id) and run it for the 15 subscribers of outputs/retention_priority.csv. For each subscriber: (i) read tenure_months and the number of failed recharges (n_failed_6m) from the SQLite database of Part A with SQL, and build the subscriber's full feature row for re-scoring with the same feature-building function you wrote for Part B (keep it in a shared Python file, for example features.py, that both your Part B code and copilot.py import; n_success_6m, n_failed_6m and recency_days are not stored columns and must be computed from recharges as of 2026-03-31, with SQL NULL sums treated as 0 as in Part B). Missing values read from SQLite can arrive as Python None (a one-row frame keeps them as None); convert them to NaN (for example df.replace({None: np.nan})) before calling the pipeline, otherwise a missing payment_mode is treated as a category and the probability changes; (ii) take churn_probability from the file (it came from the model you saved in Part B) — and also re-score the subscriber with outputs/churn_model.joblib loaded in this script and assert the two agree to 4 decimals — and derive risk_band: High if the probability is at least 0.40, Medium if at least 0.20, otherwise Low; (iii) read the segment name from outputs/segments.csv; (iv) retrieve the top 3 policy chunks with the query retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges; (v) call the model with a system message that starts with RETENTION BRIEF, tells it to reply with one JSON object only and to use only the policy context, and a user message of exactly the form FACTS: newline, the lines subscriber_id: …, risk_band: …, tenure_months: …, failed_recharges_6m: …, segment: …, a blank line, POLICY CONTEXT: newline, the three chunks each preceded by [<file name>] on its own line (write tenure_months and failed_recharges_6m as integers, for example 3, never 3.0 or None: the mock converts them with int(), and pandas often returns them as floats, so cast them with int(...) first); (vi) validate the reply with a Pydantic model RetentionBrief (subscriber_id string, risk_band a Literal of High, Medium, Low, recommended_action string, policy_source string) using the same parse-and-retry approach as task 3, and add your own consistency checks: the returned subscriber_id and risk_band must equal the ones you sent and policy_source must be the name of a real policy file. Write outputs/retention_briefs.jsonl (one line per subscriber with the facts and the validated brief). In the README report how many briefs were valid, the count per risk_band and per distinct recommended action, and a table of the rule you can verify from the policy text: a High subscriber with 3 or more failed recharges is offered the auto-renew setup call and grace extension; otherwise a High subscriber with tenure of 12 months or more is offered the loyalty discount of 15 percent; otherwise a High subscriber gets the free add-on pack for 2 months; Medium and Low subscribers get no offer. Reference (exact structure, counts depend on your Part B model): with the reference random forest all 15 briefs are valid and consistent — 13 High and 2 Medium; 4 with the setup call, 4 with the 15 percent discount, 5 with the free add-on pack and 2 with "No retention offer applies". These counts are illustrative: one of the 15 (TP01015) has a churn probability of about 0.40, right on the High cut-off, so on another library build it can flip to High (14 / 1), and the offer counts shift with it, depending on which subscribers sit near the cut-off on your build; what is graded is that your own counts agree with your own probabilities and the rule. Every brief must follow the rule above and carry retention_offers_policy.txt as its source. Finish the README's Limitations and Next Steps with at least four honest limitations (for example: synthetic data, a single time window, a deterministic mock instead of a real model, the test-set-based priority list, thin retrieval-threshold margin).
Acceptance criteria (Part D is complete when…)

call_llm behaves as specified for 401, 404, 429 and "length", and the four demonstrations reproduce the references.
The three classifier prompts, the extraction run and the retrieval evaluation match the exact references; the extraction run never crashes and records manual_review instead.
All grounded answers use only retrieved context, the unanswerable questions get the exact fallback sentence, and the chunk-size comparison is reported.
All 15 retention briefs are validated by Pydantic, pass the consistency checks and follow the stated rule; the README documents every Part D number.
Submission
Submit one public GitHub repository link, pointing to branch main, for the whole project. The repository must contain: the two unmodified supplied files, requirements.txt, .gitignore, all source code for Parts A–D (including sql/queries.sql, llm_client.py and copilot.py), the committed outputs listed in Required Repository Contents, and a single README.md with the sections Overview, Reproduce, Part A, Part B, Part C, Part D, Limitations and Next Steps and every reported number. All work must be on the single branch main; a link to any other branch, or a link that does not clearly resolve to a branch, will not be graded. This one link is the whole deliverable: any other link placed inside the repository or the README will not be opened or graded. Do not submit images, screenshots, PDFs, slide decks, presentations, video or audio; the entire project is text and code in the repository.