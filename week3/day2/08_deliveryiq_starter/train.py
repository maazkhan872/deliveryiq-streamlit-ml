"""
DeliveryIQ - File 2 of 4: train.py
==================================
Run from repo root:
  python week3/day2/08_deliveryiq_starter/train.py

Splits data cleanly (60/20/20 stratified, random_state=42), tunes and compares a baseline and
candidate models on the validation rows, chooses the warning cutoff, shows one false alarm and
one missed late order, evaluates the sealed test rows once, and saves the winning Pipeline to
`artifacts/deliveryiq_v1.joblib`.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from pipeline import SAFE_FEATURES, TARGET_COL, add_domain_features, build_pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_orders.csv"
ARTIFACT_PATH = ROOT / "artifacts" / "deliveryiq_v1.joblib"

# Added by Maaz: candidate warning cutoffs that are tried on the validation rows
CUTOFFS = [round(c, 2) for c in np.arange(0.10, 0.91, 0.05)]


# Added by Maaz: print the confusion matrix (TN, FP, FN, TP) plus precision, recall and F1 at one cutoff
def report_at_cutoff(y_true, prob_late, cutoff: float) -> None:
    preds = (prob_late >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    print(f"TN={tn}  FP={fp}  FN={fn}  TP={tp}")
    print(f"Precision={precision_score(y_true, preds, zero_division=0):.2f}  "
          f"Recall={recall_score(y_true, preds, zero_division=0):.2f}  "
          f"F1={f1_score(y_true, preds, zero_division=0):.2f}")


def train_and_save() -> pd.DataFrame:
    """Compare baseline + candidate pipelines on validation and save the best model."""
    orders = add_domain_features(pd.read_csv(DATA_PATH))
    X = orders[SAFE_FEATURES]
    y = orders[TARGET_COL]

    # Stratified 60 / 20 / 20 split (test stays sealed until all decisions are locked).
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_pool, y_pool, test_size=0.25, random_state=42, stratify=y_pool
    )

    # Edited by Maaz: compare hyperparameters on the exact same validation split,
    # then keep the best depth for each model family
    tuning_rows = []
    best_tree_depth, best_tree_f1 = None, -1.0
    for depth in [2, 3, 4, 5]:
        tree = build_pipeline(DecisionTreeClassifier(max_depth=depth, random_state=42)).fit(X_train, y_train)
        tree_f1 = f1_score(y_val, tree.predict(X_val), zero_division=0)
        tuning_rows.append({"Model": "DecisionTree", "max_depth": str(depth), "Val F1": round(tree_f1, 2)})
        if tree_f1 > best_tree_f1:
            best_tree_depth, best_tree_f1 = depth, tree_f1

    best_forest_depth, best_forest_f1 = None, -1.0
    for depth in [3, 5, None]:
        forest = build_pipeline(
            RandomForestClassifier(n_estimators=100, max_depth=depth, random_state=42)
        ).fit(X_train, y_train)
        forest_f1 = f1_score(y_val, forest.predict(X_val), zero_division=0)
        tuning_rows.append({"Model": "RandomForest(100)", "max_depth": str(depth), "Val F1": round(forest_f1, 2)})
        if forest_f1 > best_forest_f1:
            best_forest_depth, best_forest_f1 = depth, forest_f1

    print("=== Hyperparameter Check (validation only) ===")
    print(pd.DataFrame(tuning_rows).to_string(index=False))
    print()

    candidates = [
        ("DummyClassifier", DummyClassifier(strategy="most_frequent")),
        ("LogisticRegression", LogisticRegression(max_iter=1000)),
        (f"DecisionTree(depth={best_tree_depth})", DecisionTreeClassifier(max_depth=best_tree_depth, random_state=42)),
        (
            f"RandomForest(100, depth={best_forest_depth})",
            RandomForestClassifier(n_estimators=100, max_depth=best_forest_depth, random_state=42),
        ),
    ]

    rows = []
    best_name = ""
    best_f1 = -1.0
    best_ap = -1.0
    best_pipe = None

    for name, clf in candidates:
        pipe = build_pipeline(clf).fit(X_train, y_train)
        val_preds = pipe.predict(X_val)
        val_f1 = f1_score(y_val, val_preds, zero_division=0)
        # Added by Maaz: average precision (PR-AUC) checks how well the probabilities rank late orders
        # above on-time ones. It is the standard ranking score when late orders are rare (about 12%),
        # and it is used only to break F1 ties, because the app works with probabilities and a cutoff
        val_ap = average_precision_score(y_val, pipe.predict_proba(X_val)[:, 1])
        rows.append({
            "Model": name,
            "Val Precision": round(precision_score(y_val, val_preds, zero_division=0), 2),
            "Val Recall": round(recall_score(y_val, val_preds, zero_division=0), 2),
            "Val F1": round(val_f1, 2),
            "Val Avg Precision": round(val_ap, 2),
        })
        if name != "DummyClassifier" and (val_f1, val_ap) > (best_f1, best_ap):
            best_f1 = val_f1
            best_ap = val_ap
            best_name = name
            best_pipe = pipe

    assert best_pipe is not None
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, ARTIFACT_PATH)

    scoreboard = pd.DataFrame(rows)
    print("=== DeliveryIQ Validation Scoreboard ===")
    print(scoreboard.to_string(index=False))
    print(f"\nSaved winner ({best_name}, val F1={best_f1:.2f}) -> {ARTIFACT_PATH}")

    # Added by Maaz: choose the cutoff on VALIDATION rows only
    # A missed late order (FN) means cold food and an angry customer, while a false alarm (FP) only costs
    # a small voucher, so recall counts twice as much as precision (F2 score)
    val_prob = best_pipe.predict_proba(X_val)[:, 1]
    chosen_cutoff, best_f2 = CUTOFFS[0], -1.0
    for cutoff in CUTOFFS:
        f2 = fbeta_score(y_val, (val_prob >= cutoff).astype(int), beta=2, zero_division=0)
        if f2 > best_f2:
            chosen_cutoff, best_f2 = cutoff, f2

    print(f"\n=== Validation result at chosen cutoff = {chosen_cutoff:.2f} ===")
    report_at_cutoff(y_val, val_prob, chosen_cutoff)

    
    # Added by Maaz: look at one false alarm (FP) and one missed late order (FN)
    val_preds = (val_prob >= chosen_cutoff).astype(int)
    review = X_val.copy()
    review["prob_late"] = val_prob.round(3)
    review["actual_is_late"] = y_val
    false_alarm = review[(val_preds == 1) & (y_val == 0)].sort_values("prob_late", ascending=False).head(1)
    missed_late = review[(val_preds == 0) & (y_val == 1)].sort_values("prob_late").head(1)
    print("\n--- Example false alarm (FP): warned, but the order arrived on time ---")
    print(false_alarm.to_string())
    print("\n--- Example missed late order (FN): no warning, but the order was late ---")
    print(missed_late.to_string())

    # Added by Maaz: the sealed test rows are used ONCE after the model and cutoff are locked
    test_prob = best_pipe.predict_proba(X_test)[:, 1]
    print(f"\n=== Sealed TEST result (used once) at cutoff = {chosen_cutoff:.2f} ===")
    report_at_cutoff(y_test, test_prob, chosen_cutoff)

    return scoreboard


if __name__ == "__main__":
    train_and_save()
