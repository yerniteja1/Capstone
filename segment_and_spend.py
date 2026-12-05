"""Part C — Segments, next-cycle spend model and revenue-at-risk ranking.

Consumes Part A clean data, the shared Part B features and outputs/test_scores.csv.
Writes outputs/segments.csv, outputs/retention_priority.csv and
outputs/segment_spend_summary.json (numbers quoted in the README).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import features

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SEED = 42
CLUSTER_VARS = ["tenure_months", "weekly_viewing_hours", "monthly_recharge_inr"]
CORR_VARS = ["tenure_months", "weekly_viewing_hours", "monthly_recharge_inr", "plan_price"]
# Seven behavioural / plan features for the spend model (no churn leakage columns).
SPEND_FEATURES = [
    "tenure_months", "weekly_viewing_hours", "monthly_recharge_inr", "plan_price",
    "successful_recharge_count", "failed_recharge_count", "auto_renew_yes",
]
ALPHAS = [0.001, 0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000]
K_CHOICES = (3, 4, 5)


def load_frame() -> pd.DataFrame:
    """Shared feature table + plan price + binary auto_renew + spend target."""
    subs = pd.read_csv(features.CLEAN_DIR / "subscribers.csv")
    plans = pd.read_csv(features.CLEAN_DIR / "plans.csv")
    feat = features.build_features()
    df = feat.merge(subs[["subscriber_id", "next_cycle_recharge_inr"]], on="subscriber_id")
    df = df.merge(plans[["plan_id", "monthly_price"]].rename(columns={"monthly_price": "plan_price"}),
                  on="plan_id", how="left")
    df["auto_renew_yes"] = (df["auto_renew"] == "Yes").astype(int)
    return df


def name_clusters(profile: pd.DataFrame) -> dict[int, str]:
    """Name clusters from their profile. Premium = highest recharge, At-Risk = highest churn."""
    names: dict[int, str] = {}
    premium = profile["mean_recharge"].idxmax()
    names[premium] = "Premium"
    remaining = profile.drop(index=premium)
    atrisk = remaining["churn_rate"].idxmax()
    names[atrisk] = "At-Risk"
    for cid in remaining.drop(index=atrisk).index:
        row = profile.loc[cid]
        tenure = "Established" if row["mean_tenure"] >= profile["mean_tenure"].median() else "Newer"
        hours = "Heavy-Viewing" if row["mean_hours"] >= profile["mean_hours"].median() else "Light-Viewing"
        names[cid] = f"{tenure} {hours}"
    # guarantee unique names
    seen: dict[str, int] = {}
    for cid in sorted(names):
        n = names[cid]
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[cid] = f"{n} #{seen[n]}"
    return names


ACTIONS = {
    "Premium": "Protect with proactive loyalty perks and early plan-renewal reminders.",
    "At-Risk": "Prioritise retention outreach and enable auto-renew before the next cycle.",
}


def action_for(name: str) -> str:
    if name in ACTIONS:
        return ACTIONS[name]
    if name.startswith("Newer"):
        return "Run onboarding nudges and content recommendations to build viewing habit."
    return "Cross-sell upgrades and add-ons; keep service quality high."


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load_frame()
    summary: dict = {}

    # ---------- 1. KMeans K=2..8 ----------
    scaler = StandardScaler().fit(df[CLUSTER_VARS])
    Z = scaler.transform(df[CLUSTER_VARS])
    k_rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        k_rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
    k_table = pd.DataFrame(k_rows)
    print("=== K selection ===")
    print(k_table.round(4).to_string(index=False))
    # Choose among 3/4/5: highest silhouette; ties broken by smaller K (simpler to act on).
    cand = k_table[k_table["k"].isin(K_CHOICES)]
    chosen_k = int(cand.sort_values(["silhouette", "k"], ascending=[False, True]).iloc[0]["k"])
    print(f"Chosen K = {chosen_k}")
    summary["k_table"] = k_table.round(4).to_dict(orient="records")
    summary["chosen_k"] = chosen_k

    km = KMeans(n_clusters=chosen_k, n_init=10, random_state=SEED).fit(Z)
    df["cluster"] = km.labels_

    # ---------- 2. Profiles ----------
    profile = df.groupby("cluster").agg(
        size=("subscriber_id", "size"),
        mean_tenure=("tenure_months", "mean"),
        mean_hours=("weekly_viewing_hours", "mean"),
        mean_recharge=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    names = name_clusters(profile)
    profile["segment_name"] = profile.index.map(names)
    profile["recommended_action"] = profile["segment_name"].map(action_for)
    print("\n=== Segment profiles ===")
    print(profile.round(3).to_string())
    summary["profiles"] = profile.reset_index().round(4).to_dict(orient="records")
    df["segment_name"] = df["cluster"].map(names)
    df[["subscriber_id", "cluster", "segment_name"]].to_csv(OUT / "segments.csv", index=False)

    # ---------- 3. Manual centroid check ----------
    hypo = pd.DataFrame([[4, 15, 520]], columns=CLUSTER_VARS)
    hz = scaler.transform(hypo)
    dists = np.sqrt(((km.cluster_centers_ - hz) ** 2).sum(axis=1))
    manual = int(np.argmin(dists))
    pred = int(km.predict(hz)[0])
    print(f"\nHypothetical (4 mo, 15 h/wk, INR 520): distances={dists.round(4).tolist()} "
          f"manual={manual} predict={pred} match={manual == pred}")
    assert manual == pred
    summary["hypothetical"] = {"distances": dists.round(4).tolist(), "manual": manual,
                               "predict": pred, "segment": names[manual]}

    # ---------- 4. Correlations ----------
    corr = df[CORR_VARS].corr()
    print("\n=== Correlations ===")
    print(corr.round(3).to_string())
    pairs = []
    for i, a in enumerate(CORR_VARS):
        for b in CORR_VARS[i + 1:]:
            pairs.append({"pair": f"{a} vs {b}", "corr": round(float(corr.loc[a, b]), 4)})
    high = [p for p in pairs if abs(p["corr"]) > 0.9]
    print("Pairs |r| > 0.9:", high or "none")
    summary["correlations"] = pairs
    summary["high_corr_pairs"] = high

    # ---------- 5. Spend regression (non-churned only) ----------
    nc = df[df["churned"] == 0].copy()
    X, y = nc[SPEND_FEATURES], nc["next_cycle_recharge_inr"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    def pipe(model):
        return Pipeline([("prep", ColumnTransformer(
            [("sc", StandardScaler(), SPEND_FEATURES)])), ("model", model)])

    def metrics(p):
        pr = p.predict(X_te)
        return {"test_r2": r2_score(y_te, pr), "test_mae": mean_absolute_error(y_te, pr),
                "test_rmse": float(np.sqrt(mean_squared_error(y_te, pr)))}

    results = {}
    lin = pipe(LinearRegression()).fit(X_tr, y_tr)
    results["linear"] = {"cv_r2": float(np.mean(
        GridSearchCV(pipe(LinearRegression()), {}, cv=cv, scoring="r2").fit(X_tr, y_tr).cv_results_["mean_test_score"])),
        **metrics(lin)}
    best = {}
    for name, cls in (("ridge", Ridge), ("lasso", Lasso)):
        gs = GridSearchCV(pipe(cls(max_iter=100000) if name == "lasso" else cls()),
                          {"model__alpha": ALPHAS}, cv=cv, scoring="r2").fit(X_tr, y_tr)
        best[name] = gs
        results[name] = {"best_alpha": gs.best_params_["model__alpha"], "cv_r2": float(gs.best_score_),
                         **metrics(gs.best_estimator_)}
    lasso_coef = best["lasso"].best_estimator_.named_steps["model"].coef_
    results["lasso"]["zero_coefficients"] = [f for f, c in zip(SPEND_FEATURES, lasso_coef) if c == 0]
    print("\n=== Spend regression (non-churned, 80/20) ===")
    print(json.dumps(results, indent=2, default=float))
    summary["spend_n"] = {"non_churned": len(nc), "train": len(X_tr), "test": len(X_te)}
    summary["spend_models"] = results

    # ---------- 6. Coefficient stability (5 subsamples) ----------
    rng = np.random.RandomState(SEED)
    lin_coefs, ridge_coefs = [], []
    for _ in range(5):
        idx = rng.choice(len(X_tr), size=int(0.8 * len(X_tr)), replace=False)
        Xs, ys = X_tr.iloc[idx], y_tr.iloc[idx]
        lin_coefs.append(pipe(LinearRegression()).fit(Xs, ys).named_steps["model"].coef_)
        ridge_coefs.append(pipe(Ridge(alpha=30)).fit(Xs, ys).named_steps["model"].coef_)
    lin_sd = np.std(lin_coefs, axis=0)
    ridge_sd = np.std(ridge_coefs, axis=0)
    stab = pd.DataFrame({"feature": SPEND_FEATURES, "linear_coef_sd": lin_sd, "ridge30_coef_sd": ridge_sd})
    print("\n=== Coefficient stability across 5 subsamples ===")
    print(stab.round(4).to_string(index=False))
    summary["stability"] = {"rows": stab.round(4).to_dict(orient="records"),
                            "mean_sd_linear": float(lin_sd.mean()), "mean_sd_ridge30": float(ridge_sd.mean())}

    # ---------- 7. Revenue at risk on Part B test subscribers ----------
    ridge_model = best["ridge"].best_estimator_
    scores = pd.read_csv(OUT / "test_scores.csv")
    test = scores.merge(df, on="subscriber_id", how="left", suffixes=("", "_feat"))
    pred_spend = np.clip(ridge_model.predict(test[SPEND_FEATURES]), 0, None)
    test["predicted_next_recharge_inr"] = pred_spend
    test["expected_revenue_at_risk_inr"] = test["churn_probability"] * pred_spend
    top = test.sort_values("expected_revenue_at_risk_inr", ascending=False).head(15)
    out = top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
               "expected_revenue_at_risk_inr", "churned"]].round(4)
    out.insert(0, "rank", range(1, 16))
    out.to_csv(OUT / "retention_priority.csv", index=False)
    print("\n=== Top 15 revenue at risk ===")
    print(out.to_string(index=False))
    summary["priority"] = {"rows": len(out),
                           "total_risk_inr": float(out["expected_revenue_at_risk_inr"].sum()),
                           "actual_churners": int(out["churned"].sum())}
    print(summary["priority"])
    assert len(pd.read_csv(OUT / "segments.csv")) == 2400
    assert len(out) == 15

    (OUT / "segment_spend_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print("\nPart C complete.")


if __name__ == "__main__":
    main()
