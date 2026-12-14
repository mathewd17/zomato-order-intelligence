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

`prep_time_min` is included because represents the restaurant's historical average preparation time. It is treated as an estimated preparation duration rather than the actual time taken to prepare the current order.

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
