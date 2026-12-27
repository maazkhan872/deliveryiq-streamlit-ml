"""Unit tests for DeliveryIQ: leakage, pipeline, training, saved model and input validation."""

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


# Group 2: training and the saved model (Deliverables 2, 4 and 6) ----
def test_training_is_reproducible(trained_scoreboard):
    """Fixed random_state=42 means two training runs give the identical scoreboard."""
    pd.testing.assert_frame_equal(trained_scoreboard, train.train_and_save())


def test_scoreboard_has_baseline_and_real_models(trained_scoreboard):
    """A Dummy baseline plus at least 2 real models, and a real model beats the baseline."""
    assert trained_scoreboard["Model"].iloc[0] == "DummyClassifier"
    assert len(trained_scoreboard) >= 3
    assert trained_scoreboard["Val F1"].iloc[1:].max() > trained_scoreboard["Val F1"].iloc[0]


def test_saved_pipeline_reloads_and_predicts(trained_scoreboard):
    """joblib.load gives back a full Pipeline that returns a probability between 0 and 1."""
    model = joblib.load(train.ARTIFACT_PATH)
    row = pipeline.add_domain_features(pd.DataFrame([VALID_ORDER]))[pipeline.SAFE_FEATURES]
    assert 0.0 <= model.predict_proba(row)[0, 1] <= 1.0


def test_cutoff_controls_the_warning(trained_scoreboard):
    """A cutoff of 0 always warns and a cutoff above 1 never warns."""
    assert predict.score_order(VALID_ORDER, threshold=0.0)["warn_late"]
    assert not predict.score_order(VALID_ORDER, threshold=1.01)["warn_late"]


# Group 3: input validation before .predict_proba() (Deliverable 6) ----
@pytest.mark.parametrize(
    "field, bad_value",
    [
        ("distance_km", -5.0),
        ("distance_km", 0),
        ("distance_km", 80),
        ("item_count", 0),
        ("estimated_prep_mins", 500),
        ("is_rainy", 2),
        ("is_peak_hour", -1),
    ],
)
def test_out_of_range_inputs_rejected(field, bad_value):
    """Out-of-range values are rejected before the model is ever called."""
    with pytest.raises(ValidationError):
        predict.score_order({**VALID_ORDER, field: bad_value})


def test_missing_field_rejected():
    """An order without distance_km is rejected."""
    order = {key: value for key, value in VALID_ORDER.items() if key != "distance_km"}
    with pytest.raises(ValidationError):
        predict.score_order(order)


def test_batch_csv_rejects_bad_rows_without_crashing(trained_scoreboard, tmp_path, caplog):
    """Bad CSV rows get a REJECTED status and a log line, and the good row is still scored."""
    csv_path = tmp_path / "orders.csv"
    pd.DataFrame([VALID_ORDER, {**VALID_ORDER, "distance_km": -5.0}, {**VALID_ORDER, "is_rainy": 2}]).to_csv(
        csv_path, index=False
    )

    with caplog.at_level(logging.WARNING, logger="deliveryiq"):
        scored = predict.score_csv(csv_path, threshold=0.25)

    statuses = scored["status"].tolist()
    assert statuses[0] == "OK"
    assert all(status.startswith("REJECTED") for status in statuses[1:])
    assert scored["prob_late"].iloc[1:].isna().all()
    assert "Rejected row 1" in caplog.text