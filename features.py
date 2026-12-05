"""Part B — Shared point-in-time churn features.

Builds a 2,400-row feature table by joining clean subscribers with six-month
recharge aggregates through the fixed observation date 2026-03-31.

Features:
  Numeric (12):
    age, tenure_months, weekly_viewing_hours, monthly_recharge_inr,
    successful_recharge_count, failed_recharge_count,
    days_since_last_successful_recharge, recharge_frequency,
    avg_recharge_amount, max_recharge_amount, total_recharge_amount,
    failed_recharge_rate
  Categorical (4):
    city, gender, plan_id, auto_renew

Label: churned

Excluded from all valid models: closure_request_logged, next_cycle_recharge_inr
(leakage — known only during/after the outcome window).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CLEAN_DIR = ROOT / "data" / "clean"
OBSERVATION_DATE = pd.Timestamp("2026-03-31")
SIX_MONTHS = pd.Timedelta(days=183)

NUMERIC_FEATURES = [
    "age",
    "tenure_months",
    "weekly_viewing_hours",
    "monthly_recharge_inr",
    "successful_recharge_count",
    "failed_recharge_count",
    "days_since_last_successful_recharge",
    "recharge_frequency",
    "avg_recharge_amount",
    "max_recharge_amount",
    "total_recharge_amount",
    "failed_recharge_rate",
]

CATEGORICAL_FEATURES = ["city", "gender", "plan_id", "auto_renew"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LABEL = "churned"

LEAKAGE_COLUMNS = ["closure_request_logged", "next_cycle_recharge_inr"]


def build_features(
    subscribers_path: Path | str = CLEAN_DIR / "subscribers.csv",
    recharges_path: Path | str = CLEAN_DIR / "recharges.csv",
    include_leakage: bool = False,
) -> pd.DataFrame:
    """Build the point-in-time feature table.

    Returns a 2,400-row DataFrame with subscriber_id, all features, and churned.
    Missing values are preserved (not imputed).

    Parameters
    ----------
    include_leakage : bool
        If True, also append closure_request_logged and next_cycle_recharge_inr.
        These are leakage columns and must be excluded from all production models.
    """
    subs = pd.read_csv(subscribers_path)
    rech = pd.read_csv(recharges_path)
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"], errors="coerce")

    # Six-month recharge window through the observation date
    window_start = OBSERVATION_DATE - SIX_MONTHS
    mask = (rech["recharge_date"] >= window_start) & (rech["recharge_date"] <= OBSERVATION_DATE)
    rech_win = rech.loc[mask].copy()

    # Aggregate per subscriber
    agg = rech_win.groupby("subscriber_id").agg(
        successful_recharge_count=("status", lambda s: int((s == "success").sum())),
        failed_recharge_count=("status", lambda s: int((s == "failed").sum())),
        total_recharge_count=("status", "size"),
        avg_recharge_amount=("amount", "mean"),
        max_recharge_amount=("amount", "max"),
        total_recharge_amount=("amount", "sum"),
    ).reset_index()

    # Last successful recharge date per subscriber (computed separately)
    success_dates = (
        rech_win[rech_win["status"] == "success"]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )
    agg = agg.merge(success_dates, on="subscriber_id", how="left")

    # Days since last successful recharge
    agg["days_since_last_successful_recharge"] = (
        (OBSERVATION_DATE - agg["last_success_date"]).dt.days
    )
    agg = agg.drop(columns=["last_success_date"])

    # Derived rates
    agg["recharge_frequency"] = agg["total_recharge_count"] / 6.0  # per month
    agg["failed_recharge_rate"] = np.where(
        agg["total_recharge_count"] > 0,
        agg["failed_recharge_count"] / agg["total_recharge_count"],
        0.0,
    )

    # Merge with subscribers
    df = subs.merge(agg, on="subscriber_id", how="left")

    # No recharge → counts are zero; recency stays missing
    for col in ["successful_recharge_count", "failed_recharge_count",
                "total_recharge_count", "recharge_frequency",
                "failed_recharge_rate", "avg_recharge_amount",
                "max_recharge_amount", "total_recharge_amount"]:
        df[col] = df[col].fillna(0)

    # Ensure feature column order
    feature_df = pd.DataFrame()
    feature_df["subscriber_id"] = df["subscriber_id"]
    for col in NUMERIC_FEATURES:
        feature_df[col] = df[col]
    for col in CATEGORICAL_FEATURES:
        feature_df[col] = df[col]
    feature_df[LABEL] = df[LABEL]

    if include_leakage:
        for col in LEAKAGE_COLUMNS:
            feature_df[col] = df[col]

    return feature_df


if __name__ == "__main__":
    feat = build_features()
    print(f"Feature table: {feat.shape}")
    print(f"Features: {len(NUMERIC_FEATURES)} numeric + {len(CATEGORICAL_FEATURES)} categorical")
    print(f"Churners: {feat[LABEL].sum()}")
    print(f"Missing days_since_last_successful_recharge: {feat['days_since_last_successful_recharge'].isna().sum()}")
    print(feat[NUMERIC_FEATURES + CATEGORICAL_FEATURES + [LABEL]].head())
