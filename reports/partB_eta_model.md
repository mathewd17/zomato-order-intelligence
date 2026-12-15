# Part B — Stage 1: Delivery-Time Regression

## 1. Problem Framing and Baseline

**Business objective:** Show customers a delivery-time estimate they can trust.

**ML problem:** Supervised regression.

**Target variable:** `delivery_time_min`

**Success metric:** Root Mean Squared Error (RMSE), measured in minutes. Lower values indicate better predictions.

### Baseline Model

The baseline predicts the mean delivery time calculated from the training dataset for every test order.

| Metric | Result |
|---|---:|
| Training mean delivery time | 53.92 minutes |
| Baseline test RMSE | 14.75 minutes |
| Required improvement | 30% |
| Target test RMSE | 10.32 minutes |

**Success criterion:** The final selected model must achieve a test RMSE of 10.32 minutes or lower.


## 2. Feature Engineering and Leakage Register

### Feature Availability Decisions

The ETA model uses information assumed to be available when an order is placed.

`prep_time_min` is included because it represents the restaurant's historical average preparation time. It is treated as an estimated preparation duration rather than the actual time taken to prepare the current order.

`rider_load` is included under the assumption that current rider workload is available at order placement.

These assumptions must be verified against actual serving-time data in a production system.

### Leakage Register

| Column | Decision | Reason |
|---|---|---|
| order_id | Excluded | Unique identifier |
| customer_id | Excluded | Customer identifier; not used as a predictive feature |
| restaurant_id | Transformed | Used for restaurant joining and frequency encoding; raw ID excluded |
| order_ts | Transformed | Used to derive hour, peak-hour and cyclical features |
| city | Included | Geographic information |
| items | Included | Number of items |
| order_value_inr | Included | Order value |
| distance_km | Included | Delivery distance |
| prep_time_min | Included | Estimated preparation time assumed available at order placement |
| rider_load | Included | Current rider workload assumed available at order placement |
| weather | Included | Weather conditions |
| payment_mode | Included | Payment method |
| promo_used | Included | Promotion information |
| delivery_time_min | Excluded | Target variable |
| cancelled | Excluded | Outcome unavailable at order placement |
| refund_issued | Excluded | Outcome unavailable at order placement |

### Linear Model Design Matrix Rank Check

The linear-family models use OneHotEncoder with
`drop="first"` to avoid perfect multicollinearity
between dummy variables and the intercept.

| Measurement | Value |
|---|---:|
| Preprocessed feature columns | 32 |
| Intercept column | 1 |
| Total columns | 33 |
| Calculated matrix rank | 33 |

Since the matrix rank equals the total number of columns,
the design matrix has full column rank.

### Linear Regression: Top Three Coefficients

| Feature | Coefficient | Interpretation |
|---|---:|---|
| Heavy rain | +14.07 | Approximately 14.07 minutes higher than baseline weather |
| Distance | +11.25 | Approximately 11.25 minutes higher per standard deviation |
| Rain | +6.01 | Approximately 6.01 minutes higher than baseline weather |

The model indicates that weather conditions and delivery distance are important predictors of delivery time. Heavy rain has a stronger positive association with delivery time than ordinary rain.

### KNN Regression — Hyperparameter Tuning

KNN Regression was evaluated using 5-fold cross-validation on the training dataset. Odd values of k from 3 to 31 were tested.

| k | Mean CV RMSE (minutes) |
|---:|---:|
| 3 | 7.653 |
| 5 | 7.238 |
| 7 | 7.091 |
| 9 | 7.012 |
| 11 | 6.996 |
| 13 | 6.979 |
| 15 | 6.973 |
| 17 | 6.971 |
| 19 | 6.987 |
| 21 | 6.997 |
| 23 | 7.010 |
| 25 | 7.028 |
| 27 | 7.047 |
| 29 | 7.065 |
| 31 | 7.089 |

**Best hyperparameter:** k = 17

**Best mean CV RMSE:** 6.971 minutes.

## 3. Regularization Experiments

Ridge, Lasso and ElasticNet were evaluated using 5-fold cross-validation. Eight alpha values between 0.001 and 1000 were tested on a logarithmic scale.

| Model | Best Alpha | Mean CV RMSE |
|---|---:|---:|
| Ridge | 0.372759 | 4.7946 |
| Lasso | 0.007197 | 4.7922 |
| ElasticNet | 0.001 | 4.7945 |

Lasso achieved the lowest mean CV RMSE of 4.7922 minutes, although the difference between the three models was negligible.

### Lasso Feature Selection

Lasso assigned zero coefficients to nine features:

- items
- is_value_outlier
- price_tier
- hour_sin
- hour_cos
- city_Mumbai
- payment_mode_wallet
- cuisine_Pizza
- distance_band_medium

These features were excluded from the fitted Lasso model's predictions at the selected alpha.

### Ridge vs Lasso

Ridge uses L2 regularization, which shrinks coefficients towards zero but generally retains all features. Lasso uses L1 regularization, which can set coefficients exactly to zero and perform feature selection.

ElasticNet combines L1 and L2 regularization.

### Random Forest: OOB vs Validation Performance

The Random Forest model was evaluated using
out-of-bag scoring and the fixed ETA validation set.

| Evaluation Method | R² |
|---|---:|
| Out-of-Bag (OOB) R² | 0.8672 |
| Validation R² | 0.8642 |

The OOB and validation R² scores are very close,
indicating consistent performance across these
two evaluation methods.

### Random Forest Feature Importance

The top five features identified by both impurity-based and permutation importance were identical.

| Feature | Impurity Importance | Permutation Importance |
|---|---:|---:|
| distance_km | 0.622830 | 1.042681 |
| prep_time_min | 0.146397 | 0.212307 |
| distance_rain_interaction | 0.056382 | 0.089859 |
| rider_load | 0.028435 | 0.042135 |
| peak_hour | 0.021393 | 0.038407 |

Distance was the strongest predictor, followed by preparation time. The consistency between both importance methods provides additional confidence in these findings. Impurity-based importance can favour features with more possible split points, while permutation importance measures the effect of shuffling a feature on validation performance. Therefore, the two methods can produce different importance rankings.

Permutation importance measures the decrease in validation R² when a feature is randomly shuffled. It is not a percentage contribution.

### XGBoost Regression

XGBoost was trained with early stopping using the same validation split as Random Forest.

| Metric | Result |
|---|---:|
| Best iteration | 119 |
| Validation R2 | 0.8801 |
| Validation RMSE | 4.9543 minutes |

### Random Forest vs XGBoost

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Validation R2 | 0.8642 | 0.8801 |
| Validation RMSE | 5.2730 | 4.9543 |

XGBoost performed better on the validation dataset, achieving a higher R2 and lower RMSE. Its best iteration was 119, determined through early stopping.

XGBoost is the stronger candidate based on validation performance. Final model selection will be confirmed through subsequent evaluation.

## 4. Hyperparameter Search and Experiment Tracking

### Random Forest — Grid Search

Grid Search was performed using 5-fold cross-validation across 12 parameter combinations.

Parameters explored:
- `n_estimators`: 100, 200
- `max_depth`: None, 15, 25
- `min_samples_leaf`: 1, 5

Best cross-validation configuration:
- `max_depth`: 15
- `min_samples_leaf`: 1
- `n_estimators`: 200
- CV RMSE: 5.3700

Best validation configuration:
- `max_depth`: 15
- `min_samples_leaf`: 5
- `n_estimators`: 200
- Validation RMSE: 5.2622

### XGBoost — Random Search

Randomized Search was performed using 5-fold cross-validation across 20 randomly sampled parameter combinations.

Parameters explored:
- `n_estimators`: 100, 200, 300, 500, 700
- `max_depth`: 3, 4, 5, 6, 8
- `learning_rate`: 0.01, 0.03, 0.05, 0.1
- `subsample`: 0.7, 0.8, 0.9, 1.0
- `colsample_bytree`: 0.7, 0.8, 0.9, 1.0
- `min_child_weight`: 1, 3, 5, 7

Best configuration:
- `n_estimators`: 200
- `max_depth`: 3
- `learning_rate`: 0.1
- `subsample`: 0.9
- `colsample_bytree`: 0.9
- `min_child_weight`: 3
- CV RMSE: 4.9304
- Validation RMSE: 4.9354

### Experiment Tracking

A total of 32 configurations were recorded in `experiments/experiment_log.csv`:
- 12 Random Forest Grid Search experiments.
- 20 XGBoost Random Search experiments.

A SHA-256 hash of `data/train.csv` was recorded for every experiment to maintain dataset version consistency.

Test metrics were intentionally left blank because the test dataset is reserved for final evaluation after model selection.

## 5. Residual and Segment Analysis

### Overall Test Performance

The final XGBoost model achieved a test RMSE of **4.9732 minutes**.

| Metric | Result |
|---|---:|
| Test RMSE | 4.9732 |
| Residual Mean | 0.0047 |
| Residual Standard Deviation | 4.9742 |

The residual mean is close to zero, indicating that the model has very little overall systematic prediction bias.

In business terms, a typical delivery-time estimate is off by approximately 5 minutes.

### City-wise Error Analysis

| City | Test Orders | RMSE |
|---|---:|---:|
| Bengaluru | 518 | 4.8378 |
| Delhi | 450 | 4.6847 |
| Hyderabad | 426 | 5.0226 |
| Mumbai | 525 | 4.7220 |
| Pune | 473 | 5.5765 |

Pune has the highest RMSE at 5.5765 minutes, indicating that the model is least reliable for this city.

### Distance-wise Error Analysis

Distance was divided into three bands:

- Short: 0–2 km
- Medium: Above 2 km and up to 5 km
- Long: Above 5 km

| Distance Band | Test Orders | RMSE | Residual Std |
|---|---:|---:|---:|
| Short | 540 | 3.5636 | 3.5668 |
| Medium | 1,075 | 4.0187 | 4.0206 |
| Long | 686 | 5.0943 | 5.0980 |
| Distance Missing | 91 | 13.7236 | 13.7989 |

Orders with missing distance were excluded from the three distance bands and evaluated separately.

The results show a widening pattern of prediction errors as delivery distance increases. RMSE rises from 3.56 minutes for short-distance orders to 5.09 minutes for long-distance orders.

Orders with missing distance have substantially higher errors, with an RMSE of 13.72 minutes.

### Business Implications and Model Limitations

The model provides reasonably accurate estimates for orders with known delivery distances, particularly short-distance orders. Customer-facing estimates should communicate greater uncertainty for longer-distance orders and especially for orders with missing distance.

The model is less reliable for orders with missing distance. Model also shows comparatively higher errors in Pune. Additionally, the model's overall performance does not guarantee equal accuracy across every city or distance segment, so segment-level monitoring is important.

## 6. Final Model Artefact

The selected XGBoost pipeline was saved using joblib with compression enabled.

| Property | Result |
|---|---|
| Artefact | `models/eta_pipeline.joblib` |
| File size | 0.05 MB |
| Maximum allowed size | 25 MB |
| Size validation | Passed |
| Serialization format | Joblib |
| SHA-256 | `4b54e087251c09bec77049fa3143ffb9bd9b6dd0664be3432934253353a13857` |

The saved pipeline was successfully reloaded using joblib and tested on five rows from `data/test.csv`.

Sample predictions (minutes):

- 49.8542
- 56.0625
- 58.5490
- 33.7676
- 57.4227

The model size validation passed, and the reloaded pipeline successfully generated predictions.

**Security:** Model files must only be loaded from trusted sources because loading an untrusted joblib file can execute malicious code.

### Final Model Evaluation and Success Criterion

The selected XGBoost model achieved the following results on the untouched test set:

| Metric | Result |
|---|---:|
| Test RMSE | 4.9732 minutes |
| Test MAE | 3.6042 minutes |
| Test R² | 0.8863 |

The baseline test RMSE was 14.75 minutes. The final model reduced RMSE by approximately 66.28%, exceeding the required 30% improvement.

The final model results are recorded in the single `FINAL` row of `experiments/experiment_log.csv`.