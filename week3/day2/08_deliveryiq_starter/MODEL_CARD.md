# Model Card: DeliveryIQ Late-Risk Classifier v1

## 1. Problem framing and leakage check

- **Target `y`:** `is_late` (1 = the order arrived more than 30 minutes late, 0 = on time).
- **Prediction moment:** immediately after checkout, so only clues known at checkout may be used.
- **Safe features `X`:** `distance_km`, `item_count`, `estimated_prep_mins`, `is_rainy`, `is_peak_hour`, and one derived feature, `estimated_total_mins = estimated_prep_mins + 2 * distance_km`.
- **Rejected columns:**

| Column             | Why it was rejected                                                                                                          |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| `delivery_mins`    | Future leakage. `is_late` is defined as `delivery_mins > 30` (checked on all 300 rows), so this column is the answer itself. |
| `actual_prep_mins` | Future leakage. It is only known after the kitchen has finished, not at checkout.                                            |
| `order_id`         | Identifier only. It has no predictive meaning and could let a model memorise rows.                                           |

## 2. Intended use

- **Intended use:** warn QuickBite operations and customers at checkout when an order has a high risk of arriving more than 30 minutes late, so ops can add a rider, adjust the promised time or offer a voucher.
- **Intended users:** the QuickBite operations team, with a person deciding what to do about each warning.
- **Not intended for:** judging or paying riders, blocking customers, or any decision about a person.

## 3. Dataset

- `data/delivery_orders.csv`: 300 **fictional** QuickBite orders, 37 of them late (12.3%), with no missing values.
- Value ranges: distance 1 to 8 km, estimated prep 7 to 15 minutes.
- No personal data is used: there are no names, phone numbers, addresses or CNICs in the file, and `order_id` is not a model input.
- **Split:** stratified 60 / 20 / 20 with `random_state=42`, done **before** any imputer, encoder or scaler is fitted.

| Split       | Orders | Late orders |
| ----------- | ------ | ----------- |
| Train       | 180    | 23          |
| Validation  | 60     | 7           |
| Sealed test | 60     | 7           |

## 4. Pipeline

One scikit-learn `Pipeline` that is fitted on training rows only:

- numeric columns: `SimpleImputer(median)` then `StandardScaler`
- the 0/1 flags `is_rainy` and `is_peak_hour`: `SimpleImputer(most_frequent)` then `OneHotEncoder(handle_unknown="ignore")`
- the classifier

The winning pipeline is saved with `joblib.dump()` and reloaded in `predict.py` with `joblib.load()`. Every order is checked with a Pydantic schema **before** `.predict_proba()` is called (for example `distance_km` must be above 0 and at most 50, flags must be 0 or 1). Invalid rows are rejected with a reason and logged.

## 5. Baseline and candidate models (validation, same split)

| Model                                 | Val Precision | Val Recall | Val F1 | Val Avg Precision |
| ------------------------------------- | ------------- | ---------- | ------ | ----------------- |
| DummyClassifier (baseline)            | 0.00          | 0.00       | 0.00   | 0.12              |
| LogisticRegression                    | 0.60          | 0.43       | 0.50   | 0.76              |
| DecisionTree (depth 2)                | 0.62          | 0.71       | 0.67   | 0.51              |
| **RandomForest (100 trees, depth 5)** | 0.62          | 0.71       | 0.67   | 0.72              |

- **Tuning:** tree depths 2, 3, 4, 5 and forest depths 3, 5, None were compared on validation only. Depth 2 was best for the tree. Depth 5 and None tied for the forest, and the first (depth 5) was kept.
- **Model choice:** the decision tree and the random forest tied on validation F1 (0.67). The tie was broken with average precision (PR-AUC), the usual ranking score when late orders are rare. The random forest won (0.72 vs 0.51). A depth-2 tree also gives only four different probabilities, which would make the cutoff slider in the app almost meaningless.
- **Honest caveat:** validation has only 7 late orders, so moving one order changes F1 a lot. The tree-versus-forest choice is within noise.

## 6. Chosen cutoff and reason

**Chosen cutoff: 0.25.** It was picked on the validation rows by the F2 score, which counts recall twice as much as precision.

- A **false alarm (FP)** costs a small voucher or an extra rider.
- A **missed late order (FN)** means cold food and an unhappy customer.
- QuickBite has not given real costs, so "a miss is worse than a false alarm" is an **assumption**.

| Cutoff            | TN  | FP  | FN  | TP  | Precision | Recall | F1   | F2   |
| ----------------- | --- | --- | --- | --- | --------- | ------ | ---- | ---- |
| **0.25 (chosen)** | 47  | 6   | 1   | 6   | 0.50      | 0.86   | 0.63 | 0.75 |
| 0.35              | 49  | 4   | 2   | 5   | 0.56      | 0.71   | 0.62 | 0.68 |
| 0.50              | 50  | 3   | 2   | 5   | 0.62      | 0.71   | 0.67 | 0.69 |

The app slider lets ops move the cutoff, and 0.25 is its default.

## 7. Results

| Set                                 | TN  | FP  | FN  | TP  | Precision | Recall | F1   |
| ----------------------------------- | --- | --- | --- | --- | --------- | ------ | ---- |
| Validation at 0.25                  | 47  | 6   | 1   | 6   | 0.50      | 0.86   | 0.63 |
| **Sealed test at 0.25** (used once) | 48  | 5   | 1   | 6   | 0.55      | 0.86   | 0.67 |

The test set was opened only once, after the model and the cutoff were locked.

## 8. Error analysis (validation, cutoff 0.25)

- **False alarm (FP):** an order of 6.8 km, 5 items, 13 minutes prep, dry weather, peak hour. The model said 69% late, but it arrived on time. Long distance plus peak hour looks risky, but the model cannot see the real rider speed or traffic on that day.
- **Missed late order (FN):** an order of 3.4 km, 5 items, 13 minutes prep, dry weather, off-peak. The model said 0% late, but it was late. Nothing visible at checkout looked risky, so the delay probably came from something that is not in the features, such as a slow kitchen or a rider problem.

## 9. Subgroup check, fairness and limitations

The table uses the 120 orders the model never trained on (validation plus test, 14 late orders) at cutoff 0.25. It is **descriptive only** and was not used to change the model or the cutoff.

| Group               | Orders | Late | Warned | Recall | Precision |
| ------------------- | ------ | ---- | ------ | ------ | --------- |
| Rainy               | 22     | 3    | 7      | 1.00   | 0.43      |
| Dry                 | 98     | 11   | 16     | 0.82   | 0.56      |
| Peak hour           | 40     | 10   | 21     | 1.00   | 0.48      |
| Off-peak            | 80     | 4    | 2      | 0.50   | 1.00      |
| Distance up to 4 km | 58     | 2    | 5      | 0.50   | 0.20      |
| Distance above 4 km | 62     | 12   | 18     | 0.92   | 0.61      |

- The model catches most late orders in peak hour and on long routes, but it **misses about half of the rare late orders in off-peak and on short routes** (2 of 4 and 1 of 2).
- Short routes also get many false alarms (5 warnings, 1 correct).
- These groups hold very few late orders, so **no firm conclusion** can be drawn from them.
- **Fairness gap:** the data has no delivery area, rider or customer details, so area-level fairness cannot be checked. If far areas also happen to be poorer or underserved, the model would warn them more often. This must be checked with real area data before production.
- The data is small and fictional (37 late orders in total).

## 10. Drift and monitoring

Things that can change after launch: monsoon and Ramadan peak hours, new delivery areas, more or fewer riders, and kitchens getting faster or slower. Before relying on the model, track the weekly late rate, the share of warnings, and recall on orders that turn out late. Retrain if the late rate or recall moves a lot, and always keep a person in the loop for decisions.

## 11. When NOT to use this model

- **Do not use ML for deterministic delivery charges** (`distance_km * PKR 50`). That is a fixed rule, so a plain formula is exact, cheaper and easy to explain.
- Do not use it to judge or pay riders. It never saw rider data, and a wrong warning would punish someone for something outside their control.
- Do not use it for areas, seasons or order types that are not in the training data.

## 12. How to reproduce

```bash
pip install -r requirements.txt
python week3/day2/08_deliveryiq_starter/train.py
python week3/day2/08_deliveryiq_starter/predict.py
python -m pytest -q week3/day2/08_deliveryiq_starter/tests
streamlit run week3/day2/08_deliveryiq_starter/app.py
```
