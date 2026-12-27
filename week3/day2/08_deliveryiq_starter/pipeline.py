"""
DeliveryIQ - File 1 of 4: pipeline.py
=====================================
Defines the target, the checkout-safe features, the rejected (leaky) columns and the
leak-free preprocessing + classifier Pipeline.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
#from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Added by Maaz: PROBLEM FRAMING
# Target y: is_late (1 = the order arrives more than 30 minutes late, 0 = on time).
# Prediction moment: right after checkout so only clues known at checkout may be used as features
TARGET_COL = "is_late"

# Safe features X: all of these are known at checkout
NUMERIC_FEATURES = [
    "distance_km",
    "item_count",
    "estimated_prep_mins",
    "estimated_total_mins",  
]

# is_rainy and is_peak_hour are 0/1 flags so they are treated as categories and one-hot encoded
CATEGORICAL_FEATURES = ["is_rainy", "is_peak_hour"]
SAFE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Added by Maaz: LEAKAGE CHECK - columns rejected from X 
REJECTED_COLUMNS = {
    "delivery_mins": "Future leakage: is_late is defined as delivery_mins > 30, so it IS the answer.",
    "actual_prep_mins": "Future leakage: only known after the kitchen finishes, not at checkout.",
    "order_id": "Identifier: no predictive meaning and it would let the model memorise rows.",
}


def add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with checkout-safe derived features."""
    out = df.copy()
    # Edited by Maaz: estimated_total_mins = prep time + 2 minutes per km of distance
    # It only uses checkout-safe columns so it cannot leak the outcome.
    out["estimated_total_mins"] = out["estimated_prep_mins"] + 2 * out["distance_km"]
    return out


def build_pipeline(classifier=None) -> Pipeline:
    """Wrap imputation, one-hot encoding, scaling and a classifier in one leak-free Pipeline."""
    if classifier is None:
        classifier = LogisticRegression(max_iter=1000)

    # Edited by Maaz: numbers get median imputing + scaling, 0/1 flags get imputing + one-hot encoding
    # Everything lives in one Pipeline so the imputer/encoder/scaler are fitted on training rows only
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("prep", preprocessor),
        ("model", classifier),
    ])
