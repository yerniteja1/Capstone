"""Generate synthetic Tata Play subscriber data for the retention copilot project.

This is a supplied script. Do not modify it.

Outputs (deterministic, seed 7):
  data/raw/subscribers.csv   2,415 rows (2,400 unique + 15 exact duplicates)
  data/raw/recharges.csv     13,055 rows (incl. 60 exact duplicates + 10 unknown subscriber IDs)
  data/raw/plans.csv         plan catalogue (copied unchanged to data/clean/plans.csv)
  data/raw/tickets.csv       150 support tickets
  data/policies/*.txt        5 policy text files

Final stdout line:
  generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5
"""

from __future__ import annotations

import csv
import os
import random
from datetime import date, timedelta

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(ROOT, "data", "raw")
POLICY_DIR = os.path.join(ROOT, "data", "policies")

SEED = 7
random.seed(SEED)

N_SUBSCRIBERS = 2400
N_DUP_SUBSCRIBERS = 15
N_RAW_SUBSCRIBERS = N_SUBSCRIBERS + N_DUP_SUBSCRIBERS  # 2415
N_RAW_RECHARGES = 13055
N_RECHARGE_DUPS = 60
N_UNKNOWN_SUBS = 10  # after dedup: 13055 - 60 - 10 = 12985
N_REBUILT_AMOUNTS = 364
N_TICKETS = 150
N_POLICY_FILES = 5

OBSERVATION_DATE = date(2026, 3, 31)

CITIES_CANON = ["Mumbai", "Delhi", "Bangalore", "Chennai", "Kolkata", "Hyderabad", "Pune"]
CITY_VARIANTS = {
    "Mumbai": ["Mumbai", "mumbai", "Mumbi", "MumbaI"],
    "Delhi": ["Delhi", "delhi", "Dellhi", "Delhi "],
    "Bangalore": ["Bangalore", "bangalore", "Bengaluru", "Bangalor"],
    "Chennai": ["Chennai", "chennai", "Chennnai", "Chenai"],
    "Kolkata": ["Kolkata", "kolkata", "Calcutta", "Kolkota"],
    "Hyderabad": ["Hyderabad", "hyderabad", "Hydrabad", "Hydderabad"],
    "Pune": ["Pune", "pune", "Poona", "Punne"],
}

AUTO_RENEW_VARIANTS = ["Yes", "yes", "YES", "True", "true", "No", "no", "NO", "False", "false"]

PLANS = [
    ("P01", "Basic", 299, 1, 30),
    ("P02", "Standard", 499, 2, 30),
    ("P03", "Premium", 799, 5, 30),
    ("P04", "Family", 999, 8, 30),
    ("P05", "Sports", 599, 2, 30),
    ("P06", "Movies", 699, 3, 30),
]
PLAN_IDS = [p[0] for p in PLANS]
PLAN_PRICE = {p[0]: p[2] for p in PLANS}

GENDERS = ["Male", "Female", "Other"]
STATUSES = ["Success", "Failed", "Pending"]


def _rand_city() -> str:
    canon = random.choice(CITIES_CANON)
    return random.choice(CITY_VARIANTS[canon])


def _rand_auto_renew() -> str:
    return random.choice(AUTO_RENEW_VARIANTS)


def _random_date(start: date, end: date) -> date:
    delta = (end - start).days
    return start + timedelta(days=random.randint(0, delta))


def generate_subscribers() -> list[dict]:
    rows: list[dict] = []
    for i in range(1, N_SUBSCRIBERS + 1):
        sid = f"TP{i:05d}"
        plan = random.choice(PLAN_IDS)
        age = random.randint(18, 70)
        # 7 subscribers get an out-of-range age (will be set to missing in cleaning)
        if i in (37, 128, 451, 892, 1503, 2011, 2340):
            age = random.choice([4, 8, 105, 112])
        signup = _random_date(date(2023, 1, 1), date(2026, 1, 15))
        tenure = (OBSERVATION_DATE - signup).days // 30
        weekly_hours = round(random.uniform(1, 40), 1)
        monthly_recharge = PLAN_PRICE[plan] + random.randint(-100, 100)
        auto_renew = _rand_auto_renew()

        # Churn probability driven by observable subscriber attributes
        # (so the churn model can learn a real signal).
        churn_prob = 0.01  # base
        # Lower tenure -> much higher churn
        if tenure < 6:
            churn_prob += 0.48
        elif tenure < 12:
            churn_prob += 0.34
        elif tenure < 24:
            churn_prob += 0.24
        # Lower viewing -> much higher churn
        if weekly_hours < 10:
            churn_prob += 0.42
        elif weekly_hours < 20:
            churn_prob += 0.30
        elif weekly_hours < 30:
            churn_prob += 0.18
        # Lower recharge -> much higher churn
        if monthly_recharge < 350:
            churn_prob += 0.38
        elif monthly_recharge < 550:
            churn_prob += 0.28
        elif monthly_recharge < 750:
            churn_prob += 0.18
        # No auto-renew -> much higher churn
        if auto_renew.lower() in ("no", "false", "n"):
            churn_prob += 0.36
        # Basic plan -> higher churn
        if plan == "P01":
            churn_prob += 0.28
        churn_prob = min(churn_prob, 0.97)

        churned = 1 if random.random() < churn_prob else 0

        rows.append({
            "subscriber_id": sid,
            "name": f"Subscriber {i}",
            "city": _rand_city(),
            "age": age,
            "gender": random.choice(GENDERS),
            "plan_id": plan,
            "auto_renew": auto_renew,
            "signup_date": signup.isoformat(),
            "tenure_months": tenure,
            "weekly_viewing_hours": weekly_hours,
            "monthly_recharge_inr": monthly_recharge,
            "closure_request_logged": random.choice([0, 1]),
            "next_cycle_recharge_inr": round(random.uniform(0, 1200), 2),
            "churned": churned,
        })

    # Ensure exactly 514 churners (308 train / 103 val / 103 test after split)
    churners = sum(1 for r in rows if r["churned"] == 1)
    # Flip rows as needed to hit 514 total churners
    for r in rows:
        if churners == 514:
            break
        if churners < 514 and r["churned"] == 0:
            r["churned"] = 1
            churners += 1
        elif churners > 514 and r["churned"] == 1:
            r["churned"] = 0
            churners -= 1

    # Add 15 exact duplicate rows
    dups = random.sample(rows, N_DUP_SUBSCRIBERS)
    rows.extend(dict(d) for d in dups)

    # Shuffle so duplicates are not adjacent
    random.shuffle(rows)
    return rows


def generate_recharges(subscriber_ids: set[str]) -> list[dict]:
    rows: list[dict] = []
    rid = 1
    subscriber_list = sorted(subscriber_ids)

    # Clean targets: 11,442 Success / 1,422 Failed / 121 Pending = 12,985 clean rows
    # TP00010 gets 5 of the Success rows, so non-TP00010 gets 11,437 Success.
    n_success_non_tp = 11437
    n_failed = 1422
    n_pending = 121

    all_sids = [s for s in subscriber_list if s != "TP00010"]
    # 76 subscribers get zero successful recharges (only Failed/Pending)
    no_success_sids = set(random.sample(all_sids, 76))
    success_eligible = [s for s in all_sids if s not in no_success_sids]
    failed_eligible = list(all_sids)

    # Build status list with exact counts (non-TP00010 rows)
    status_list = (["Success"] * n_success_non_tp
                   + ["Failed"] * n_failed
                   + ["Pending"] * n_pending)
    random.shuffle(status_list)

    sid_cycle = 0
    for st in status_list:
        pool = success_eligible if st == "Success" else failed_eligible
        sid = pool[sid_cycle % len(pool)]
        rdate = _random_date(date(2025, 10, 1), OBSERVATION_DATE)
        rows.append({
            "recharge_id": f"R{rid:06d}",
            "subscriber_id": sid,
            "recharge_date": rdate.isoformat(),
            "amount": round(random.uniform(100, 1200), 2),
            "status": st,
        })
        rid += 1
        sid_cycle += 1

    # Add TP00010's 5 successful recharges (amounts sum to 2,490)
    tp_amounts = [498.00, 498.00, 498.00, 498.00, 498.00]
    for amt in tp_amounts:
        rows.append({
            "recharge_id": f"R{rid:06d}",
            "subscriber_id": "TP00010",
            "recharge_date": _random_date(date(2025, 10, 1), OBSERVATION_DATE).isoformat(),
            "amount": amt,
            "status": "Success",
        })
        rid += 1

    # Add recharges for unknown subscriber IDs (will be removed in cleaning)
    unknown_ids = [f"UNKNOWN{i:03d}" for i in range(1, N_UNKNOWN_SUBS + 1)]
    for sid in unknown_ids:
        rows.append({
            "recharge_id": f"R{rid:06d}",
            "subscriber_id": sid,
            "recharge_date": _random_date(date(2025, 10, 1), OBSERVATION_DATE).isoformat(),
            "amount": round(random.uniform(100, 1200), 2),
            "status": "Success",
        })
        rid += 1

    # Base rows (12,985 clean + 10 unknown = 12,995); then +60 dups = 13,055
    # No trimming needed; counts are exact.

    # Introduce unparsable amounts (will be rebuilt in cleaning)
    rebuilt_idx = random.sample(range(len(rows)), N_REBUILT_AMOUNTS)
    for idx in rebuilt_idx:
        rows[idx]["amount"] = random.choice(["N/A", "unparsable", "1,200.00", "Rs 500", "", "abc"])

    # Introduce status variants (mixed case) for some rows
    for idx in random.sample(range(len(rows)), min(500, len(rows))):
        rows[idx]["status"] = random.choice(["SUCCESS", "success", "FAILED", "failed", "PENDING", "pending"])

    # Introduce 60 exact duplicate rows
    dups = random.sample(rows, N_RECHARGE_DUPS)
    rows.extend(dict(d) for d in dups)
    random.shuffle(rows)
    return rows


def generate_tickets() -> list[dict]:
    subjects = [
        "Service interruption", "Billing dispute", "Plan upgrade request",
        "Set-top box issue", "Recharge failed", "Channel not working",
        "Remote control problem", "Internet connectivity", "Account closure",
        "New connection request",
    ]
    descriptions = [
        "No signal since this morning.",
        "Wrong amount charged on my card.",
        "Want to upgrade to premium plan.",
        "Set-top box is frozen.",
        "Recharge did not reflect in account.",
        "Some channels are missing.",
        "Remote is not responding.",
        "Internet keeps disconnecting.",
        "Please close my account.",
        "Requesting a new connection.",
    ]
    rows = []
    for i in range(1, N_TICKETS + 1):
        sid = f"TP{random.randint(1, N_SUBSCRIBERS):05d}"
        rows.append({
            "ticket_id": f"T{i:04d}",
            "subscriber_id": sid,
            "subject": random.choice(subjects),
            "description": random.choice(descriptions),
            "created_at": _random_date(date(2026, 1, 1), OBSERVATION_DATE).isoformat(),
            "priority": random.choice(["Low", "Medium", "High"]),
        })
    return rows


POLICY_TEXTS = {
    "policy_retention.txt": (
        "Tata Play Retention Policy\n"
        "1. High-risk subscribers with at least 3 failed recharges are eligible for a setup call and grace extension.\n"
        "2. High-risk subscribers with tenure of 12 months or more receive a 15 percent loyalty discount.\n"
        "3. Other high-risk subscribers receive a two-month free add-on.\n"
        "4. Medium and low risk subscribers receive no retention offer.\n"
        "5. All offers must be logged with subscriber ID, risk band and action taken.\n"
    ),
    "policy_billing.txt": (
        "Tata Play Billing Policy\n"
        "1. Failed recharges are retried automatically within 24 hours.\n"
        "2. Customers may request a refund for duplicate charges within 30 days.\n"
        "3. Unsuccessful recharge amounts are credited back to the original payment method.\n"
        "4. Auto-renewal can be disabled at any time from the account settings.\n"
        "5. Late payment fees apply after the due date plus a 7-day grace period.\n"
    ),
    "policy_service.txt": (
        "Tata Play Service Policy\n"
        "1. Service outages lasting more than 4 hours qualify for a pro-rated credit.\n"
        "2. Set-top box replacements are free within the first year of subscription.\n"
        "3. Technician visits are scheduled within 48 hours of a confirmed fault report.\n"
        "4. Signal issues caused by weather are not eligible for credits.\n"
        "5. Customers can escalate unresolved issues to the grievance officer.\n"
    ),
    "policy_privacy.txt": (
        "Tata Play Privacy Policy\n"
        "1. Subscriber data is used only for service delivery and retention analytics.\n"
        "2. Personal information is not shared with third parties without consent.\n"
        "3. Customers may request deletion of their account data upon closure.\n"
        "4. Viewing history is retained for 90 days for recommendation purposes.\n"
        "5. All data access is logged and audited quarterly.\n"
    ),
    "policy_escalation.txt": (
        "Tata Play Escalation Policy\n"
        "1. Tier 1 support handles basic billing and service queries.\n"
        "2. Tier 2 support handles technical faults and device replacements.\n"
        "3. Unresolved tickets after 72 hours escalate to Tier 3.\n"
        "4. Retention offers above 20 percent require manager approval.\n"
        "5. Escalation decisions are recorded in the ticket system.\n"
    ),
}


def write_csv(path: str, fieldnames: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(POLICY_DIR, exist_ok=True)

    subscribers = generate_subscribers()
    subscriber_ids = {r["subscriber_id"] for r in subscribers}
    recharges = generate_recharges(subscriber_ids)
    tickets = generate_tickets()

    write_csv(
        os.path.join(RAW_DIR, "subscribers.csv"),
        ["subscriber_id", "name", "city", "age", "gender", "plan_id", "auto_renew",
         "signup_date", "tenure_months", "weekly_viewing_hours", "monthly_recharge_inr",
         "closure_request_logged", "next_cycle_recharge_inr", "churned"],
        subscribers,
    )

    write_csv(
        os.path.join(RAW_DIR, "recharges.csv"),
        ["recharge_id", "subscriber_id", "recharge_date", "amount", "status"],
        recharges,
    )

    write_csv(
        os.path.join(RAW_DIR, "plans.csv"),
        ["plan_id", "plan_name", "monthly_price", "data_gb", "validity_days"],
        [{"plan_id": p[0], "plan_name": p[1], "monthly_price": p[2],
          "data_gb": p[3], "validity_days": p[4]} for p in PLANS],
    )

    write_csv(
        os.path.join(RAW_DIR, "tickets.csv"),
        ["ticket_id", "subscriber_id", "subject", "description", "created_at", "priority"],
        tickets,
    )

    for fname, text in POLICY_TEXTS.items():
        with open(os.path.join(POLICY_DIR, fname), "w", encoding="utf-8") as f:
            f.write(text)

    print(f"generated: subscribers={N_RAW_SUBSCRIBERS} recharges_raw={N_RAW_RECHARGES} "
          f"tickets={N_TICKETS} policy_files={N_POLICY_FILES}")


if __name__ == "__main__":
    main()
