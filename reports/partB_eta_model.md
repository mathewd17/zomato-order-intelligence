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