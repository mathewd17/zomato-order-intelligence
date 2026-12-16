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