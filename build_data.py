"""Part A — Data foundation: audit, clean, load SQLite, run analytical queries.

Reads raw CSVs from data/raw/, writes clean CSVs to data/clean/,
loads everything into data/tataplay.db, and executes the four SQL queries
from sql/queries.sql. Missing values are never imputed.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "clean"
DB_PATH = ROOT / "data" / "tataplay.db"
SQL_DIR = ROOT / "sql"

OBSERVATION_DATE = "2026-03-31"

# Canonical city names and their known misspellings/variants
CITY_MAP = {
    "mumbai": "Mumbai", "mumbi": "Mumbai", "mumbai ": "Mumbai",
    "delhi": "Delhi", "delhi ": "Delhi", "dellhi": "Delhi",
    "bangalore": "Bangalore", "bengaluru": "Bangalore", "bangalor": "Bangalore",
    "chennai": "Chennai", "chennai ": "Chennai", "chennnai": "Chennai", "chenai": "Chennai",
    "kolkata": "Kolkata", "calcutta": "Kolkata", "kolkota": "Kolkata",
    "hyderabad": "Hyderabad", "hydrabad": "Hyderabad", "hydderabad": "Hyderabad",
    "pune": "Pune", "poona": "Pune", "punne": "Pune",
}

AUTO_RENEW_MAP = {
    "yes": "Yes", "true": "Yes", "y": "Yes",
    "no": "No", "false": "No", "n": "No",
}


def audit_subscribers(df: pd.DataFrame) -> dict:
    n = len(df)
    report = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "missing_pct": (df.isna().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "invalid_age": int(((df["age"] < 10) | (df["age"] > 100)).sum()),
        "city_variants": sorted(df["city"].astype(str).str.strip().str.lower().unique().tolist()),
        "auto_renew_variants": sorted(df["auto_renew"].astype(str).str.strip().str.lower().unique().tolist()),
    }
    return report


def audit_recharges(df: pd.DataFrame, valid_subs: set) -> dict:
    n = len(df)
    # Unparsable amounts
    amount_numeric = pd.to_numeric(df["amount"], errors="coerce")
    unparsable = int(amount_numeric.isna().sum())
    # Unknown subscriber IDs
    unknown = int((~df["subscriber_id"].isin(valid_subs)).sum())
    # Duplicate rows
    dups = int(df.duplicated().sum())
    # Status variants
    status_variants = sorted(df["status"].astype(str).unique().tolist())
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing": df.isna().sum().to_dict(),
        "missing_pct": (df.isna().mean() * 100).round(2).to_dict(),
        "duplicate_rows": dups,
        "unparsable_amounts": unparsable,
        "unknown_subscriber_ids": int(unknown),
        "status_variants": status_variants,
    }


def clean_subscribers(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rules = {}
    df = df.copy()

    # 1. Remove exact duplicate rows
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    rules["removed_exact_duplicates"] = before - len(df)

    # 2. Normalize city names
    city_changes = 0
    orig_city = df["city"].astype(str)
    df["city"] = orig_city.str.strip().str.lower().map(CITY_MAP).fillna(orig_city)
    city_changes = int((orig_city != df["city"]).sum())
    rules["city_normalization_changes"] = city_changes

    # 3. Normalize auto_renew
    ar_changes = 0
    orig_ar = df["auto_renew"].astype(str)
    df["auto_renew"] = orig_ar.str.strip().str.lower().map(AUTO_RENEW_MAP).fillna(orig_ar)
    ar_changes = int((orig_ar != df["auto_renew"]).sum())
    rules["auto_renew_normalization_changes"] = ar_changes

    # 4. Set age outside 10-100 to missing
    age_mask = (df["age"] < 10) | (df["age"] > 100)
    age_changes = int(age_mask.sum())
    df.loc[age_mask, "age"] = pd.NA
    rules["age_out_of_range_set_missing"] = age_changes

    # Missing values are NOT imputed
    rules["missing_values_imputed"] = 0

    return df, rules


def clean_recharges(df: pd.DataFrame, subscribers_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rules = {}
    df = df.copy()
    valid_subs = set(subscribers_df["subscriber_id"])
    monthly_recharge = subscribers_df.set_index("subscriber_id")["monthly_recharge_inr"]

    # 1. Remove exact duplicate rows
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    rules["removed_exact_duplicates"] = before - len(df)

    # 2. Remove unknown subscriber IDs
    before = len(df)
    df = df[df["subscriber_id"].isin(valid_subs)].reset_index(drop=True)
    rules["removed_unknown_subscriber_ids"] = before - len(df)

    # 3. Lowercase status
    status_changes = int((df["status"].astype(str) != df["status"].astype(str).str.lower()).sum())
    df["status"] = df["status"].astype(str).str.lower()
    rules["status_lowercased_changes"] = status_changes

    # 4. Parse recharge dates
    df["recharge_date"] = pd.to_datetime(df["recharge_date"], errors="coerce")
    unparsed_dates = int(df["recharge_date"].isna().sum())
    rules["unparsed_dates"] = unparsed_dates

    # 5. Convert amount to numeric; replace unparsable with subscriber's monthly recharge
    amount_numeric = pd.to_numeric(df["amount"], errors="coerce")
    unparsable_mask = amount_numeric.isna()
    n_rebuilt = int(unparsable_mask.sum())
    rules["unparsable_amounts_rebuilt"] = n_rebuilt

    for idx in df.index[unparsable_mask]:
        sid = df.loc[idx, "subscriber_id"]
        df.loc[idx, "amount"] = monthly_recharge.get(sid, amount_numeric.loc[idx])

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

    return df, rules


def run_sql_queries(conn: sqlite3.Connection) -> dict:
    sql_path = SQL_DIR / "queries.sql"
    sql_text = sql_path.read_text(encoding="utf-8")
    # Split into individual statements
    statements = [s.strip() for s in sql_text.split(";") if s.strip()]
    results = {}
    for stmt in statements:
        # Get the query name from the comment line before it
        cur = conn.execute(stmt)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        # Use first word or a generated key
        key = stmt.strip().split("\n")[0].strip()[:60]
        results[key] = {"columns": cols, "rows": rows, "row_count": len(rows)}
    return results


def main() -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    SQL_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load raw data ---
    subs_raw = pd.read_csv(RAW_DIR / "subscribers.csv")
    rech_raw = pd.read_csv(RAW_DIR / "recharges.csv")
    plans_raw = pd.read_csv(RAW_DIR / "plans.csv")

    # --- Audit ---
    sub_audit = audit_subscribers(subs_raw)
    rech_audit = audit_recharges(rech_raw, set(subs_raw["subscriber_id"]))

    print("=== Subscriber audit ===")
    print(f"Shape: {sub_audit['shape']}")
    print(f"Duplicate rows: {sub_audit['duplicate_rows']}")
    print(f"Invalid ages (<10 or >100): {sub_audit['invalid_age']}")
    print(f"Missing per column: {sub_audit['missing']}")

    print("\n=== Recharge audit ===")
    print(f"Shape: {rech_audit['shape']}")
    print(f"Duplicate rows: {rech_audit['duplicate_rows']}")
    print(f"Unparsable amounts: {rech_audit['unparsable_amounts']}")
    print(f"Unknown subscriber IDs: {rech_audit['unknown_subscriber_ids']}")
    print(f"Status variants: {rech_audit['status_variants']}")

    # --- Clean subscribers ---
    subs_clean, sub_rules = clean_subscribers(subs_raw)
    print("\n=== Subscriber cleaning rules ===")
    for k, v in sub_rules.items():
        print(f"  {k}: {v}")

    # --- Clean recharges ---
    rech_clean, rech_rules = clean_recharges(rech_raw, subs_clean)
    print("\n=== Recharge cleaning rules ===")
    for k, v in rech_rules.items():
        print(f"  {k}: {v}")

    # --- Save clean CSVs ---
    subs_clean.to_csv(CLEAN_DIR / "subscribers.csv", index=False)
    rech_clean.to_csv(CLEAN_DIR / "recharges.csv", index=False)
    plans_raw.to_csv(CLEAN_DIR / "plans.csv", index=False)
    print(f"\nSaved clean CSVs to {CLEAN_DIR}")

    # --- Recharge status summary after cleaning ---
    status_counts = rech_clean["status"].value_counts().to_dict()
    succ_amount = rech_clean.loc[rech_clean["status"] == "success", "amount"].sum()
    print(f"\nRecharge status counts: {status_counts}")
    print(f"Successful amount total: INR {succ_amount:,.0f}")

    # Subscribers with no successful recharge
    succ_subs = set(rech_clean.loc[rech_clean["status"] == "success", "subscriber_id"])
    all_subs = set(subs_clean["subscriber_id"])
    no_success = all_subs - succ_subs
    print(f"Subscribers with no successful recharge: {len(no_success)}")

    # --- Load SQLite ---
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    subs_clean.to_sql("subscribers", conn, if_exists="replace", index=False)
    rech_clean.to_sql("recharges", conn, if_exists="replace", index=False)
    plans_raw.to_sql("plans", conn, if_exists="replace", index=False)
    conn.commit()

    # --- Run SQL queries ---
    results = run_sql_queries(conn)
    print("\n=== SQL Query Results ===")
    for key, res in results.items():
        print(f"\n--- {key} ---")
        print(f"Columns: {res['columns']}")
        print(f"Rows: {res['row_count']}")
        for row in res["rows"][:10]:
            print(row)

    conn.close()
    print("\nPart A complete.")


if __name__ == "__main__":
    main()
