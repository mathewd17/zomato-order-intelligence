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

## 3. Logistic Regression

### Default Logistic Regression

A Logistic Regression model was trained using default settings with a maximum of 1,000 iterations. Predictions were evaluated using the default classification threshold of 0.5.

**Confusion Matrix**

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 2,227 | 8 |
| Actual 1 | 144 | 13 |

**Evaluation Metrics**

| Metric | Score |
|---|---:|
| Precision | 0.6190 |
| Recall | 0.0828 |
| F1-score | 0.1461 |

The default model achieves relatively high precision but very low recall. It identifies only 13 out of 157 actual cancellations, missing most cancelled orders.

**Predicted Classes vs Probabilities — First Five Test Orders**

| Order | Actual Class | Predicted Class | Cancellation Probability |
|---|---:|---:|---:|
| 1 | 0 | 0 | 0.019010 |
| 2 | 0 | 0 | 0.199382 |
| 3 | 0 | 0 | 0.011906 |
| 4 | 0 | 0 | 0.007556 |
| 5 | 1 | 1 | 0.545039 |

### Class-weighted Logistic Regression

A second Logistic Regression model was trained using `class_weight="balanced"` to give greater importance to the minority class.

**Confusion Matrix**

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 1,655 | 580 |
| Actual 1 | 41 | 116 |

**Evaluation Metrics**

| Metric | Score |
|---|---:|
| Precision | 0.1667 |
| Recall | 0.7389 |
| F1-score | 0.2720 |

The class-weighted model substantially improves recall, identifying 116 out of 157 actual cancellations. However, this improvement comes at the cost of lower precision and a higher number of false positives.

**Predicted Classes vs Probabilities — First Five Test Orders**

| Order | Actual Class | Predicted Class | Cancellation Probability |
|---|---:|---:|---:|
| 1 | 0 | 0 | 0.189988 |
| 2 | 0 | 1 | 0.775349 |
| 3 | 0 | 0 | 0.141454 |
| 4 | 0 | 0 | 0.096471 |
| 5 | 1 | 1 | 0.941452 |

### Comparison: Default vs Class-weighted Logistic Regression

| Metric | Default | Class-weighted |
|---|---:|---:|
| Precision | 0.6190 | 0.1667 |
| Recall | 0.0828 | 0.7389 |
| F1-score | 0.1461 | 0.2720 |
| True Positives | 13 | 116 |
| False Negatives | 144 | 41 |
| False Positives | 8 | 580 |
| True Negatives | 2,227 | 1,655 |

The class-weighted model is considerably better at identifying cancelled orders, increasing recall from 8.28% to 73.89%. However, it generates substantially more false positives, reducing precision from 61.90% to 16.67%.

This demonstrates the trade-off between identifying more cancellations and generating additional false alarms. The final operating threshold will be selected later using the business cost of false positives and false negatives.

## 4. Model Comparison Using Stratified 5-Fold Cross-Validation

Five approaches were evaluated using stratified 5-fold cross-validation with shuffle enabled and random state 42. The same folds were used for all five approaches to ensure a fair comparison.

SMOTE was applied within the training portion of each fold using an imbalanced-learn pipeline. Validation folds were not resampled.

### Cross-validation Results

| Model | Precision | Recall | F1 | PR-AUC | PR-AUC Std | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5262 | 0.0559 | 0.1005 | 0.2627 | 0.0350 | 0.7777 |
| Balanced Logistic Regression | 0.1524 | 0.6774 | 0.2488 | 0.2511 | 0.0317 | 0.7764 |
| Logistic Regression + SMOTE | 0.1537 | 0.6854 | 0.2510 | 0.2525 | 0.0316 | 0.7748 |
| Random Forest | 0.5043 | 0.0863 | 0.1466 | 0.2381 | 0.0244 | 0.7636 |
| XGBoost | 0.1794 | 0.5735 | 0.2730 | 0.2471 | 0.0251 | 0.7633 |

### Observations

- Default Logistic Regression achieved the highest mean PR-AUC of 0.2627.
- Balanced Logistic Regression and SMOTE substantially improved recall compared with the default model.
- XGBoost achieved the highest F1 score of 0.2730.
- Random Forest recorded the lowest mean PR-AUC of 0.2381.
- SMOTE and class weighting produced similar results.

### Model Selection

Default Logistic Regression was the highest-performing approach based on mean CV PR-AUC.

However, its PR-AUC difference compared with SMOTE was only 0.0102, which is smaller than one fold standard deviation (0.0350). Therefore, these results should be treated as a near-tie rather than evidence of a decisive performance advantage.

From an operational perspective, higher recall may be desirable because missing a genuine cancellation could result in lost revenue. However, higher recall also produces more false alarms, increasing intervention costs.

The final operational decision will also consider threshold selection and the relative costs of false negatives and false positives.