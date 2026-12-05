"""Part B — Churn prediction: leakage experiment, model selection, scoring.

Pipeline:
  1. Load features from features.py
  2. Stratified train/validation/test split (1440/480/480, seed 42)
  3. Leakage experiment: RF with vs without closure_request_logged / next_cycle_recharge_inr
  4. ColumnTransformer (fit on train only): median+scale numeric, most-frequent+OHE categorical
  5. Baselines + tree depth sweep 1-10
  6. Tune LR (5 C values) and RF (45 combos) with 5-fold CV on training only
  7. Threshold selection on validation only (0.10-0.90, step 0.05)
  8. Final test evaluation vs no-action / everyone-offered
  9. Save model and test_scores.csv
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    recall_score,
    precision_score,
    accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import features

ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = ROOT / "outputs"
RANDOM_SEED = 42
COST_MISSED = 1200  # INR per missed churner
COST_OFFER = 300    # INR per needless offer

# Threshold grid
THRESHOLDS = np.arange(0.10, 0.91, 0.05)

# Logistic regression C values (5)
LR_C_VALUES = [0.01, 0.1, 1.0, 10.0, 100.0]

# Random forest grid: 3 x 3 x 5 = 45 combinations (225 fits with 5-fold CV)
RF_GRID = {
    "n_estimators": [100, 300, 500],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5, 10, 15, 20],
    "min_samples_leaf": [1],
    "max_features": ["sqrt"],
}


def load_and_split() -> tuple:
    """Load features and split into train/validation/test."""
    df = features.build_features()
    y = df[features.LABEL].values
    X = df.drop(columns=[features.LABEL, "subscriber_id"])

    # Hold out 20% test (stratified)
    X_temp, X_test, y_temp, y_test, ids_temp, ids_test = train_test_split(
        X, y, df["subscriber_id"], test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )
    # 80% of 2400 = 1920; 25% of 1920 = 480 validation rows; 1440 remain for training.
    X_train, X_val, y_train, y_val, ids_train, ids_val = train_test_split(
        X_temp, y_temp, ids_temp, test_size=0.25, random_state=RANDOM_SEED, stratify=y_temp
    )

    print(f"Split: train={len(X_train)} val={len(X_val)} test={len(X_test)}")
    print(f"Train churners: {y_train.sum()}, Val churners: {y_val.sum()}, Test churners: {y_test.sum()}")

    return X_train, X_val, X_test, y_train, y_val, y_test, ids_train, ids_val, ids_test


def build_preprocessor(numeric_features, categorical_features):
    """Build a ColumnTransformer fit on training data only."""
    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])
    return preprocessor


def cost_at_threshold(y_true, y_prob, threshold, cost_missed=COST_MISSED, cost_offer=COST_OFFER):
    """Compute business cost at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    cost = cost_missed * fn + cost_offer * fp
    return cost, {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def leakage_experiment(preprocessor, X_train, y_train, X_val, y_val,
                       X_train_leak, X_val_leak):
    """Demonstrate leakage: RF with vs without leakage columns.

    The preprocessor is fit on training data only. The valid model uses only
    non-leakage features; the leaky model adds closure_request_logged and
    next_cycle_recharge_inr (known only during/after the outcome window).
    """
    from sklearn.metrics import f1_score as _f1
    from sklearn.pipeline import Pipeline as _Pipeline

    # Fit preprocessor on training data only
    preprocessor.fit(X_train, y_train)
    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    # Get feature names after transform
    ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_names = list(ohe.get_feature_names_out(features.CATEGORICAL_FEATURES))
    all_feature_names = list(features.NUMERIC_FEATURES) + cat_names

    # Valid model: exclude leakage columns
    valid_feature_names = [c for c in all_feature_names
                           if c not in features.LEAKAGE_COLUMNS]
    valid_idx = [all_feature_names.index(c) for c in valid_feature_names]
    X_train_valid = X_train_t[:, valid_idx]
    X_val_valid = X_val_t[:, valid_idx]

    rf_valid = RandomForestClassifier(n_estimators=100, max_depth=10,
                                      random_state=RANDOM_SEED)
    rf_valid.fit(X_train_valid, y_train)
    val_pred_valid = rf_valid.predict(X_val_valid)
    val_f1_valid = _f1(y_val, val_pred_valid)

    # Leaky model: add the two leakage columns (raw numeric, imputed+ scaled)
    leak_pre = _Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    leak_train = leak_pre.fit_transform(X_train_leak[features.LEAKAGE_COLUMNS])
    leak_val = leak_pre.transform(X_val_leak[features.LEAKAGE_COLUMNS])

    X_train_leak_all = np.hstack([X_train_valid, leak_train])
    X_val_leak_all = np.hstack([X_val_valid, leak_val])

    rf_leak = RandomForestClassifier(n_estimators=100, max_depth=10,
                                     random_state=RANDOM_SEED)
    rf_leak.fit(X_train_leak_all, y_train)
    val_pred_leak = rf_leak.predict(X_val_leak_all)
    val_f1_leak = _f1(y_val, val_pred_leak)

    print(f"\n=== Leakage experiment (validation F1) ===")
    print(f"Valid model (no leakage): {val_f1_valid:.4f}")
    print(f"Leaky model (with leakage): {val_f1_leak:.4f}")
    print(f"Leakage inflation: {val_f1_leak - val_f1_valid:+.4f}")

    return {"valid_f1": float(val_f1_valid), "leaky_f1": float(val_f1_leak)}


def run_baselines_and_depth_sweep(preprocessor, X_train, y_train, X_val, y_val):
    """Run baselines and tree depth sweep."""
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)

    # Confirm no missing values after transform
    print(f"\nMissing values in transformed train: {pd.isna(X_train_t).sum().sum()}")
    print(f"Missing values in transformed val: {pd.isna(X_val_t).sum().sum()}")

    # Baselines
    results = {}

    # Logistic regression baseline
    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    lr.fit(X_train_t, y_train)
    lr_val_pred = lr.predict(X_val_t)
    results["logistic_regression"] = {
        "val_f1": f1_score(y_val, lr_val_pred),
        "val_recall": recall_score(y_val, lr_val_pred),
        "val_precision": precision_score(y_val, lr_val_pred),
        "val_accuracy": accuracy_score(y_val, lr_val_pred),
    }

    # Unrestricted decision tree
    dt = DecisionTreeClassifier(random_state=RANDOM_SEED)
    dt.fit(X_train_t, y_train)
    dt_val_pred = dt.predict(X_val_t)
    results["decision_tree_unrestricted"] = {
        "val_f1": f1_score(y_val, dt_val_pred),
        "val_recall": recall_score(y_val, dt_val_pred),
        "val_precision": precision_score(y_val, dt_val_pred),
        "val_accuracy": accuracy_score(y_val, dt_val_pred),
    }

    # Random forest baseline
    rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_SEED)
    rf.fit(X_train_t, y_train)
    rf_val_pred = rf.predict(X_val_t)
    results["random_forest_baseline"] = {
        "val_f1": f1_score(y_val, rf_val_pred),
        "val_recall": recall_score(y_val, rf_val_pred),
        "val_precision": precision_score(y_val, rf_val_pred),
        "val_accuracy": accuracy_score(y_val, rf_val_pred),
    }

    print("\n=== Validation baselines ===")
    for name, r in results.items():
        print(f"  {name}: F1={r['val_f1']:.4f}, Recall={r['val_recall']:.4f}, "
              f"Precision={r['val_precision']:.4f}, Acc={r['val_accuracy']:.4f}")

    # Tree depth sweep
    print("\n=== Tree depth sweep (train accuracy vs val churn F1) ===")
    depth_results = []
    for depth in range(1, 11):
        dt = DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_SEED)
        dt.fit(X_train_t, y_train)
        train_acc = accuracy_score(y_train, dt.predict(X_train_t))
        val_f1 = f1_score(y_val, dt.predict(X_val_t))
        depth_results.append({"depth": depth, "train_accuracy": train_acc, "val_f1": val_f1})
        print(f"  Depth {depth:2d}: train_acc={train_acc:.4f}, val_f1={val_f1:.4f}")

    return results, depth_results, X_train_t, X_val_t


def cv_grid_search(preprocessor, X_train, y_train, model_name, param_grid, scoring="f1"):
    """Run cross-validation grid search on training data only."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    best_score = -1
    best_params = None
    results = []

    param_keys = list(param_grid.keys())
    param_values = list(param_grid.values())
    n_combos = 1
    for v in param_values:
        n_combos *= len(v)
    n_fits = n_combos * 5
    print(f"\n  Grid: {n_combos} combinations × 5 folds = {n_fits} fits")

    for combo in itertools.product(*param_values):
        params = dict(zip(param_keys, combo))
        fold_scores = []
        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr = X_train.iloc[train_idx] if hasattr(X_train, "iloc") else X_train[train_idx]
            X_vl = X_train.iloc[val_idx] if hasattr(X_train, "iloc") else X_train[val_idx]
            y_tr = y_train[train_idx]
            y_vl = y_train[val_idx]

            # Fit preprocessor on this CV train fold only
            preproc_cv = ColumnTransformer(
                transformers=[
                    ("num", Pipeline([
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]), features.NUMERIC_FEATURES),
                    ("cat", Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]), features.CATEGORICAL_FEATURES),
                ]
            )
            X_tr_t = preproc_cv.fit_transform(X_tr)
            X_vl_t = preproc_cv.transform(X_vl)

            if model_name == "logistic_regression":
                model = LogisticRegression(C=params["C"], max_iter=1000, random_state=RANDOM_SEED)
            else:
                model = RandomForestClassifier(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    min_samples_split=params["min_samples_split"],
                    min_samples_leaf=params["min_samples_leaf"],
                    max_features=params["max_features"],
                    random_state=RANDOM_SEED,
                )
            model.fit(X_tr_t, y_tr)
            pred = model.predict(X_vl_t)
            fold_scores.append(f1_score(y_vl, pred))

        mean_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)
        results.append({"params": params, "mean_f1": mean_score, "std_f1": std_score})
        if mean_score > best_score:
            best_score = mean_score
            best_params = params

    print(f"  Best F1: {best_score:.4f} with params: {best_params}")
    return best_params, best_score, results


def select_threshold(model_pipeline, X_val, y_val):
    """Select threshold on validation data minimizing business cost."""
    val_probs = model_pipeline.predict_proba(X_val)[:, 1]
    best_threshold = 0.5
    best_cost = float("inf")
    best_confusion = None

    threshold_results = []
    for th in THRESHOLDS:
        cost, confusion = cost_at_threshold(y_val, val_probs, th)
        threshold_results.append({"threshold": th, "cost": cost, **confusion})
        if cost < best_cost:
            best_cost = cost
            best_threshold = th
            best_confusion = confusion

    print(f"\n=== Threshold selection (validation) ===")
    print(f"Best threshold: {best_threshold:.2f}, Cost: INR {best_cost:,.0f}")
    print(f"Confusion: TN={best_confusion['tn']}, FP={best_confusion['fp']}, "
          f"FN={best_confusion['fn']}, TP={best_confusion['tp']}")

    return best_threshold, best_cost, threshold_results


def evaluate_on_test(model_pipeline, X_test, y_test, threshold, ids_test):
    """Final evaluation on held-out test set."""
    test_probs = model_pipeline.predict_proba(X_test)[:, 1]
    test_pred = (test_probs >= threshold).astype(int)

    cost, confusion = cost_at_threshold(y_test, test_probs, threshold)
    test_f1 = f1_score(y_test, test_pred)
    test_recall = recall_score(y_test, test_pred)
    test_precision = precision_score(y_test, test_pred)
    test_accuracy = accuracy_score(y_test, test_pred)

    # No-action policy (predict all 0): cost = 1200 × total churners
    total_churners = int(y_test.sum())
    no_action_cost = COST_MISSED * total_churners
    # Everyone-offered policy (predict all 1): cost = 300 × total non-churners
    total_non_churners = len(y_test) - total_churners
    everyone_cost = COST_OFFER * total_non_churners

    print(f"\n=== Test evaluation ===")
    print(f"Threshold: {threshold:.2f}")
    print(f"F1: {test_f1:.4f}, Recall: {test_recall:.4f}, Precision: {test_precision:.4f}")
    print(f"Confusion: TN={confusion['tn']}, FP={confusion['fp']}, FN={confusion['fn']}, TP={confusion['tp']}")
    print(f"Test cost: INR {cost:,.0f}")
    print(f"No-action policy cost: INR {no_action_cost:,.0f}")
    print(f"Everyone-offered policy cost: INR {everyone_cost:,.0f}")

    # Acceptance checks
    print(f"\n=== Acceptance checks ===")
    print(f"Test cost <= 74,160: {cost <= 74160} (actual: {cost:,.0f})")
    print(f"Recall >= 0.55: {test_recall >= 0.55} (actual: {test_recall:.4f})")
    print(f"F1 >= 0.50: {test_f1 >= 0.50} (actual: {test_f1:.4f})")

    confusion = {k: int(v) for k, v in confusion.items()}
    cost = int(cost)
    return {
        "test_f1": test_f1,
        "test_recall": test_recall,
        "test_precision": test_precision,
        "test_accuracy": test_accuracy,
        "test_cost": cost,
        "confusion": confusion,
        "no_action_cost": no_action_cost,
        "everyone_cost": everyone_cost,
        "threshold": threshold,
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Split ---
    (X_train, X_val, X_test, y_train, y_val, y_test,
     ids_train, ids_val, ids_test) = load_and_split()

    # --- Preprocessor ---
    preprocessor = build_preprocessor(features.NUMERIC_FEATURES, features.CATEGORICAL_FEATURES)

    # --- Leakage experiment ---
    # Load features including the two leakage columns (for the experiment only)
    leak_df = features.build_features(include_leakage=True)
    leak_indexed = leak_df.set_index("subscriber_id")
    X_train_leak = leak_indexed.loc[ids_train.values].reset_index(drop=True)
    X_val_leak = leak_indexed.loc[ids_val.values].reset_index(drop=True)
    leakage = leakage_experiment(preprocessor, X_train, y_train, X_val, y_val,
                                 X_train_leak, X_val_leak)

    # --- Baselines + depth sweep ---
    baselines, depth_results, X_train_t, X_val_t = run_baselines_and_depth_sweep(
        preprocessor, X_train, y_train, X_val, y_val
    )

    # --- Save preprocessor training statistics for README ---
    preprocessor.fit(X_train, y_train)
    X_train_t_final = preprocessor.transform(X_train)
    n_features = X_train_t_final.shape[1]

    # --- CV grid search: Logistic Regression ---
    lr_params, lr_score, lr_cv_results = cv_grid_search(
        preprocessor, X_train, y_train, "logistic_regression",
        {"C": LR_C_VALUES}
    )
    print(f"LR grid: {len(LR_C_VALUES)} combinations × 5 folds = {len(LR_C_VALUES) * 5} fits")

    # --- CV grid search: Random Forest ---
    rf_params, rf_score, rf_cv_results = cv_grid_search(
        preprocessor, X_train, y_train, "random_forest", RF_GRID
    )
    n_rf_combos = 1
    for v in RF_GRID.values():
        n_rf_combos *= len(v)
    print(f"RF grid: {n_rf_combos} combinations × 5 folds = {n_rf_combos * 5} fits")

    # --- Select final model based on validation cost and interpretability ---
    # Train both models on full training data with best params
    preprocessor_full = build_preprocessor(features.NUMERIC_FEATURES, features.CATEGORICAL_FEATURES)

    # Logistic regression
    lr_final = LogisticRegression(C=lr_params["C"], max_iter=1000, random_state=RANDOM_SEED)
    lr_pipeline = Pipeline([
        ("preprocessor", preprocessor_full),
        ("classifier", lr_final),
    ])
    lr_pipeline.fit(X_train, y_train)

    # Random forest
    rf_final = RandomForestClassifier(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        min_samples_split=rf_params["min_samples_split"],
        min_samples_leaf=rf_params["min_samples_leaf"],
        max_features=rf_params["max_features"],
        random_state=RANDOM_SEED,
    )
    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor_full),
        ("classifier", rf_final),
    ])
    rf_pipeline.fit(X_train, y_train)

    # Select based on validation cost
    lr_threshold, lr_cost, lr_threshold_results = select_threshold(lr_pipeline, X_val, y_val)
    rf_threshold, rf_cost, rf_threshold_results = select_threshold(rf_pipeline, X_val, y_val)

    print(f"\n=== Model selection ===")
    print(f"LR: threshold={lr_threshold:.2f}, val_cost={lr_cost:,.0f}")
    print(f"RF: threshold={rf_threshold:.2f}, val_cost={rf_cost:,.0f}")

    # Choose RF if cost is lower or comparable, else LR (for interpretability)
    if rf_cost <= lr_cost * 1.05:
        selected_model = "random_forest"
        selected_pipeline = rf_pipeline
        selected_threshold = rf_threshold
        selected_val_cost = rf_cost
    else:
        selected_model = "logistic_regression"
        selected_pipeline = lr_pipeline
        selected_threshold = lr_threshold
        selected_val_cost = lr_cost

    print(f"Selected model: {selected_model} (threshold={selected_threshold:.2f})")

    # --- Final test evaluation ---
    test_results = evaluate_on_test(selected_pipeline, X_test, y_test, selected_threshold, ids_test)

    # --- Save model ---
    model_path = OUTPUTS_DIR / "churn_model.joblib"
    joblib.dump(selected_pipeline, model_path)
    print(f"\nSaved model to {model_path}")

    # --- Verify reload ---
    reloaded = joblib.load(model_path)
    reloaded_preds = reloaded.predict_proba(X_test)[:, 1]
    original_preds = selected_pipeline.predict_proba(X_test)[:, 1]
    print(f"Reload predictions match: {np.allclose(reloaded_preds, original_preds)}")

    # --- Save test scores ---
    test_scores = pd.DataFrame({
        "subscriber_id": ids_test.values,
        "churn_probability": selected_pipeline.predict_proba(X_test)[:, 1],
        "churned": y_test,
    })
    scores_path = OUTPUTS_DIR / "test_scores.csv"
    test_scores.to_csv(scores_path, index=False)
    print(f"Saved test scores to {scores_path} ({len(test_scores)} rows)")

    # --- Feature importances (forest) ---
    if selected_model == "random_forest":
        clf = selected_pipeline.named_steps["classifier"]
        preproc = selected_pipeline.named_steps["preprocessor"]
        importances = clf.feature_importances_
        # Get feature names after one-hot encoding
        ohe = preproc.named_transformers_["cat"].named_steps["onehot"]
        cat_feature_names = ohe.get_feature_names_out(features.CATEGORICAL_FEATURES)
        all_feature_names = list(features.NUMERIC_FEATURES) + list(cat_feature_names)
        top5 = sorted(zip(all_feature_names, importances), key=lambda x: -x[1])[:5]
        print(f"\n=== Top 5 feature importances ===")
        for name, imp in top5:
            print(f"  {name}: {imp:.4f}")

    # --- Logistic coefficient signs (always from the tuned LR pipeline) ---
    if True:
        clf = lr_pipeline.named_steps["classifier"]
        preproc = lr_pipeline.named_steps["preprocessor"]
        ohe = preproc.named_transformers_["cat"].named_steps["onehot"]
        cat_feature_names = ohe.get_feature_names_out(features.CATEGORICAL_FEATURES)
        all_feature_names = list(features.NUMERIC_FEATURES) + list(cat_feature_names)
        coefs = clf.coef_[0]
        top3 = sorted(zip(all_feature_names, coefs), key=lambda x: -abs(x[1]))[:5]
        lr_top_coefs = [(n, float(c)) for n, c in top3]
        print(f"\n=== Top 3 logistic coefficient signs ===")
        for name, coef in top3:
            print(f"  {name}: {coef:+.4f} ({'positive' if coef > 0 else 'negative'})")

    # Save summary for README
    summary = {
        "split": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
        "churners": {"train": int(y_train.sum()), "val": int(y_val.sum()), "test": int(y_test.sum())},
        "leakage": leakage,
        "baselines": baselines,
        "depth_sweep": depth_results,
        "cv": {"lr_best": lr_params, "lr_cv_f1": float(lr_score), "rf_best": rf_params, "rf_cv_f1": float(rf_score),
               "lr_grid": len(LR_C_VALUES), "rf_grid": n_rf_combos, "rf_fits": n_rf_combos * 5},
        "val_costs": {"lr": float(lr_cost), "rf": float(rf_cost)},
        "imputer_scaler_stats": {
            "numeric_medians": dict(zip(features.NUMERIC_FEATURES, map(float, preprocessor.named_transformers_["num"].named_steps["imputer"].statistics_))),
            "numeric_means": dict(zip(features.NUMERIC_FEATURES, map(float, preprocessor.named_transformers_["num"].named_steps["scaler"].mean_)))},
        "top5_importances": [(n, float(i)) for n, i in top5] if selected_model == "random_forest" else None,
        "lr_top_coefficients": lr_top_coefs,
        "acceptance": {"cost_le_74160": bool(test_results["test_cost"] <= 74160), "recall_ge_055": bool(test_results["test_recall"] >= 0.55), "f1_ge_050": bool(test_results["test_f1"] >= 0.50)},
        "n_features": n_features,
        "numeric_features": features.NUMERIC_FEATURES,
        "categorical_features": features.CATEGORICAL_FEATURES,
        "selected_model": selected_model,
        "selected_threshold": float(selected_threshold),
        "test_results": test_results,
    }
    with open(OUTPUTS_DIR / "churn_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\nPart B complete.")


if __name__ == "__main__":
    main()
