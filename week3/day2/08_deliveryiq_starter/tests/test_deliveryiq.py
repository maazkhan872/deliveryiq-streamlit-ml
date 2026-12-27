"""Unit tests for the DeliveryIQ 4-file starter."""

import logging
import sys
from pathlib import Path
import joblib
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

STARTER_DIR = Path(__file__).resolve().parent.parent
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import pipeline
import predict
import train


def test_train_and_fresh_predict():
    """Verify train.py saves deliveryiq_v1.joblib and predict.py scores valid rows."""
    scoreboard = train.train_and_save()
    assert train.ARTIFACT_PATH.exists()
    assert len(scoreboard) == 4

    res = predict.score_order(
        {"distance_km": 6.8, "item_count": 3, "estimated_prep_mins": 11, "is_rainy": 1, "is_peak_hour": 1},
        threshold=0.35,
    )
    assert 0.0 <= res["prob_late"] <= 1.0


def test_invalid_order_rejected():
    """Verify Pydantic rejects negative distance before reaching the model."""
    with pytest.raises(ValidationError):
        predict.score_order(
            {"distance_km": -5.0, "item_count": 2, "estimated_prep_mins": 10, "is_rainy": 0, "is_peak_hour": 0}
        )


# Added by Maaz: one valid order reused by the tests below
VALID_ORDER = {"distance_km": 6.8, "item_count": 3, "estimated_prep_mins": 11, "is_rainy": 1, "is_peak_hour": 1}


@pytest.fixture(scope="module")
def trained_scoreboard():
    """Train once so the saved model file exists for the tests that need it."""
    return train.train_and_save()


# Group 1: leakage check and pipeline structure (Deliverables 1 and 3) 
def test_rejected_columns_never_used_as_features():
    """Leaky or useless columns and the target must not be model inputs."""
    for column in pipeline.REJECTED_COLUMNS:
        assert column not in pipeline.SAFE_FEATURES
    assert pipeline.TARGET_COL not in pipeline.SAFE_FEATURES


def test_estimated_total_mins_feature():
    """estimated_total_mins = prep minutes + 2 * distance, and the input frame is not changed."""
    orders = pd.DataFrame([{"distance_km": 5.0, "estimated_prep_mins": 10}])
    out = pipeline.add_domain_features(orders)
    assert out.loc[0, "estimated_total_mins"] == 20.0
    assert "estimated_total_mins" not in orders.columns


def test_pipeline_contains_imputer_encoder_and_scaler():
    """The ColumnTransformer must hold SimpleImputer, OneHotEncoder and StandardScaler."""
    prep = pipeline.build_pipeline().named_steps["prep"]
    assert isinstance(prep, ColumnTransformer)
    step_types = {type(step) for _, transformer, _ in prep.transformers for _, step in transformer.steps}
    assert {SimpleImputer, OneHotEncoder, StandardScaler} <= step_types