# Model Card: Delivery-Time Estimation (ETA)

## 1. Model Overview

| Property | Description |
|---|---|
| Model name | Zomato ETA Prediction Model |
| Model type | XGBoost Regression |
| Target variable | `delivery_time_min` |
| Framework | Scikit-learn and XGBoost |
| Saved artefact | `models/eta_pipeline.joblib` |
| Evaluation dataset | `data/test.csv` |
| Evaluation records | 2,392 |

## 2. Intended Use

The model estimates the expected delivery time of a food order in minutes.

Its intended use is to support delivery-time estimates displayed to customers and help operations teams understand expected delivery durations.

The model is intended to support operational decisions, not replace human judgement in exceptional delivery situations.

It should not be used to:
- Guarantee an exact delivery time.
- Make decisions about customer eligibility or service availability.
- Penalise restaurants or delivery partners based solely on predicted delivery times.

## 3. Training Data

The model was trained using the synthetic Zomato order dataset generated for this capstone project.

| Dataset | Records | Purpose |
|---|---:|---|
| `data/train.csv` | 9,568 | Model training |
| `data/test.csv` | 2,392 | Final model evaluation |

The target variable is `delivery_time_min`.

Feature engineering includes:
- Restaurant information joined using `restaurant_id`.
- Order hour and peak-hour indicator.
- Cyclical hour encoding using sine and cosine.
- Restaurant frequency encoding based on training data.
- Distance and weather interaction features.
- Distance-based categorical bands.

The saved pipeline includes feature engineering and preprocessing so that the same transformations are applied during inference.

The preprocessing statistics and frequency counts were learned from the training dataset.

`prep_time_min` and `rider_load` were included under the assumption that these operational estimates are available when the order is placed.

## 4. Model Performance

### Overall Test Performance

The final XGBoost model was evaluated on the untouched test dataset.

| Metric | Result |
|---|---:|
| Baseline RMSE | 14.7496 minutes |
| Model RMSE | 4.9732 minutes |
| MAE | 3.6042 minutes |
| R² | 0.8863 |
| Residual mean | 0.0047 |
| Residual standard deviation | 4.9742 |
| RMSE improvement over baseline | 66.28% |

The model exceeded the required 30% improvement over the baseline.

In practical terms, the model's typical prediction error is approximately five minutes, measured using RMSE.

### City-wise Performance

| City | Test Orders | RMSE (minutes) |
|---|---:|---:|
| Bengaluru | 518 | 4.8378 |
| Delhi | 450 | 4.6847 |
| Hyderabad | 426 | 5.0226 |
| Mumbai | 525 | 4.7220 |
| Pune | 473 | 5.5765 |

Pune has the highest prediction error among the five cities, indicating comparatively lower reliability for this segment.

### Distance-wise Performance

| Distance Band | Test Orders | RMSE (minutes) |
|---|---:|---:|
| Short: 0–2 km | 540 | 3.5636 |
| Medium: Above 2–5 km | 1,075 | 4.0187 |
| Long: Above 5 km | 686 | 5.0943 |
| Distance Missing | 91 | 13.7236 |

Prediction errors increase with delivery distance. Orders with missing distance have substantially higher prediction errors.

## 5. Limitations

- The model was trained and evaluated on synthetic data and may not represent real-world Zomato delivery patterns.
- Prediction accuracy varies across cities, with Pune showing comparatively higher RMSE.
- Longer-distance orders have higher prediction errors than shorter-distance orders.
- Orders with missing distance information are substantially less reliable.
- The model depends on the availability and quality of operational inputs such as distance, preparation time and rider workload.
- Changes in traffic, restaurant operations, weather or delivery-partner availability may affect actual delivery times and are not necessarily captured by the training data.

## 6. Ethical Considerations

Delivery-time predictions should be presented as estimates rather than guaranteed delivery times.

Higher prediction errors across certain cities or distance segments could result in inconsistent customer experiences. Segment-level performance should therefore be monitored regularly.

The model should not be used as the sole basis for penalising restaurants or delivery partners because prediction errors may reflect operational conditions outside their control.

Customer and order identifiers are not required in prediction logs. Monitoring should rely on model version, endpoint, prediction and latency information without storing unnecessary personal information.

## 7. Monitoring and Maintenance

The model should be monitored for:

- Changes in input feature distributions.
- Changes in prediction error when actual delivery outcomes become available.
- Differences in performance across cities and distance bands.
- Increased prediction errors for orders with missing or unusual input values.

A significant data-drift alert should trigger investigation. Retraining should only be considered after validating the change and evaluating model performance on representative recent labelled data.

## 8. Model Artefact

| Property | Value |
|---|---|
| File | `models/eta_pipeline.joblib` |
| Format | Joblib |
| Size | Approximately 0.05 MB |
| Compression | Enabled |
| SHA-256 | `4b54e087251c09bec77049fa3143ffb9bd9b6dd0664be3432934253353a13857` |

**Security consideration:** Model files should only be loaded from trusted sources because loading an untrusted Joblib file can execute malicious code.