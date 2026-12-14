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
