## 1. Problem Framing and Imbalance Diagnostics

### Problem Definition

The objective is to predict whether an order will be cancelled so that the operations team can proactively intervene.

- Problem type: Binary classification
- Target: `cancelled`
- Positive class: 1 (cancelled)
- Negative class: 0 (not cancelled)

### Class Distribution

| Dataset | Not Cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Training | 8,942 | 626 |
| Test | 2,235 | 157 |

The cancellation rate is approximately 6.5%, indicating significant class imbalance.

### Baseline Metrics

| Metric | Result |
|---|---:|
| Never-cancelled dummy classifier accuracy | 0.9344 |
| No-skill PR-AUC | 0.0656 |

Accuracy is misleading because the majority class dominates the dataset, allowing a model that predicts every order as not cancelled to achieve 93.44% accuracy while detecting no cancellations. ROC-AUC can also obscure performance on a rare positive class, so PR-AUC is preferred because it focuses on precision and recall for cancelled orders.

### Leakage Demonstration

A logistic regression model was deliberately trained using `refund_issued` and `delivery_time_min` as features.

| Model | Test ROC-AUC |
|---|---:|
| Logistic Regression with leakage features | 0.8048 |

Both features are unavailable at order placement:
- `delivery_time_min` is determined after delivery and cannot be known when predicting cancellation.
- `refund_issued` is a downstream outcome that may occur after cancellation or order resolution.

Including these features introduces data leakage and gives the model access to information that would not be available during actual prediction.

### Updated Leakage Register

| Column | Decision | Reason |
|---|---|---|
| refund_issued | Excluded | Downstream outcome unavailable at order placement |
| delivery_time_min | Excluded | Delivery outcome unavailable at order placement; target-related leakage |