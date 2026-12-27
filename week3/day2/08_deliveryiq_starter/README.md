# DeliveryIQ: Late-Delivery Warning App

DeliveryIQ is an end-to-end tabular machine learning app for a food delivery company (QuickBite). Right after checkout it predicts whether an order will arrive **more than 30 minutes late**, so operations can warn the customer or act early.

It includes a leakage-safe scikit-learn pipeline, a comparison of a baseline and several models, a saved model, input validation, and a Streamlit app with single-order scoring and batch CSV upload.

## What is inside

| File                       | Purpose                                                                                                                                             |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pipeline.py`              | Target, safe features, rejected columns, the `estimated_total_mins` feature, and the `ColumnTransformer` + `Pipeline`                               |
| `train.py`                 | Stratified 60/20/20 split (`random_state=42`), model comparison, cutoff choice, error analysis, sealed test, saves `artifacts/deliveryiq_v1.joblib` |
| `predict.py`               | Loads the saved model, validates every order with Pydantic before scoring, logs rejected rows                                                       |
| `app.py`                   | Streamlit app: single-order prediction, cutoff slider, batch CSV upload, model card                                                                 |
| `MODEL_CARD.md`            | Intended use, dataset, metrics, cutoff choice, fairness and limitations, when not to use ML                                                         |
| `tests/test_deliveryiq.py` | pytest checks for leakage, pipeline, training, saved model and input validation                                                                     |
| `data/delivery_orders.csv` | 300 fictional orders used for training                                                                                                              |
| `data/new_orders.csv`      | 6 new orders for batch scoring                                                                                                                      |

## Setup

Python 3.10 or newer is needed. From the repository root:

```bash
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

From the repository root, in this order:

```bash
# 1. Train, compare models and save artifacts/deliveryiq_v1.joblib
python week3/day2/08_deliveryiq_starter/train.py

# 2. Score data/new_orders.csv with the saved model
python week3/day2/08_deliveryiq_starter/predict.py

# 3. Run the tests
python -m pytest -q week3/day2/08_deliveryiq_starter/tests

# 4. Start the Streamlit app
streamlit run week3/day2/08_deliveryiq_starter/app.py
```

The saved model file is not stored in git (`artifacts/` and `*.joblib` are ignored), so run `train.py` first.

## Using the app

- **Single order:** set distance, items, prep time, rain and peak hour. The app shows the late probability and a warning if it is at or above the cutoff.
- **Cutoff slider:** the default is 0.25, chosen on validation rows. Raise it for fewer warnings, lower it to catch more late orders.
- **Batch CSV upload:** upload a CSV with the columns `distance_km, item_count, estimated_prep_mins, is_rainy, is_peak_hour`. Invalid rows are rejected with a reason instead of crashing the app.
- **Model Card:** open the expander at the bottom of the page.

## Key results

Validation scores for the baseline and models (full details in `MODEL_CARD.md`):

| Model                      | Precision | Recall | F1   |
| -------------------------- | --------- | ------ | ---- |
| DummyClassifier            | 0.00      | 0.00   | 0.00 |
| LogisticRegression         | 0.60      | 0.43   | 0.50 |
| DecisionTree (depth 2)     | 0.62      | 0.71   | 0.67 |
| **RandomForest (depth 5)** | 0.62      | 0.71   | 0.67 |

The chosen cutoff is 0.25. On the sealed test set it gives TN=48, FP=5, FN=1, TP=6 (precision 0.55, recall 0.86, F1 0.67). The data is small and fictional (only 37 late orders), so these numbers can move a lot.

## Design decisions

- **No leakage:** `delivery_mins` (it defines `is_late`), `actual_prep_mins` (known only after cooking) and `order_id` are rejected as features.
- **Split before fitting:** the imputer, encoder and scaler live inside the `Pipeline`, so they only ever see training rows.
- **Cutoff chosen on validation:** a missed late order is treated as worse than a false alarm, so recall is weighted twice as much as precision (F2 score).
- **Validation before prediction:** invalid orders are rejected before `.predict_proba()` is called.
