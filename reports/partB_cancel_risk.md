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

## 5. Interpretable Decision Tree and Pruning

### Unpruned Decision Tree

A Decision Tree Classifier using the Gini criterion was trained without restricting its depth.

| Metric | PR-AUC |
|---|---:|
| Training PR-AUC | 1.0000 |
| Test PR-AUC | 0.0815 |

The unpruned tree achieved perfect training performance but performed poorly on the test set, indicating severe overfitting.

### Pruned Decision Tree

To control tree complexity, the following parameters were used:

- `criterion="gini"`
- `max_depth=5`
- `min_samples_leaf=50`

| Metric | PR-AUC |
|---|---:|
| Training PR-AUC | 0.2317 |
| Test PR-AUC | 0.2132 |

Pruning significantly reduced overfitting. The train-test gap decreased from 0.9185 to 0.0185, while test PR-AUC improved from 0.0815 to 0.2132.

### Root Node Gini Impurity Verification

The root node Gini impurity was calculated manually using the class proportions in the training dataset.

Formula:

Gini = 1 - (p0² + p1²)

Training class counts:

- Not cancelled: 8,942
- Cancelled: 626
- Total: 9,568

| Calculation | Gini Impurity |
|---|---:|
| Manual calculation | 0.12229160957371832 |
| Scikit-learn root impurity | 0.12229160957371843 |

The assertion with a tolerance of 1e-9 passed, confirming that the manual calculation matches the library implementation.

### Pruned Decision Tree Rules

The following rules were extracted from the pruned tree, with the displayed depth limited to 4.

Pruned Decision Tree Rules:
```text
|--- numeric__distance_km <= 1.52
|   |--- categorical__payment_mode_cod <= 0.50
|   |   |--- numeric__order_value_inr <= 0.02
|   |   |   |--- numeric__rider_load <= 0.36
|   |   |   |   |--- numeric__distance_rain_interaction <= 1.33
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__distance_rain_interaction >  1.33
|   |   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  0.36
|   |   |   |   |--- numeric__distance_km <= 1.02
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__distance_km >  1.02
|   |   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  0.02
|   |   |   |--- numeric__rider_load <= 1.07
|   |   |   |   |--- numeric__promo_used <= 0.44
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__promo_used >  0.44
|   |   |   |   |   |--- class: 0
|   |   |   |--- numeric__rider_load >  1.07
|   |   |   |   |--- numeric__distance_km <= 0.05
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__distance_km >  0.05
|   |   |   |   |   |--- class: 0
|   |--- categorical__payment_mode_cod >  0.50
|   |   |--- numeric__rider_load <= 1.78
|   |   |   |--- numeric__order_value_inr <= 0.05
|   |   |   |   |--- numeric__rider_load <= -0.35
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__rider_load >  -0.35
|   |   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  0.05
|   |   |   |   |--- numeric__rider_load <= 0.36
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__rider_load >  0.36
|   |   |   |   |   |--- class: 0
|   |   |--- numeric__rider_load >  1.78
|   |   |   |--- class: 0
|--- numeric__distance_km >  1.52
|   |--- numeric__rider_load <= 0.36
|   |   |--- categorical__payment_mode_cod <= 0.50
|   |   |   |--- numeric__order_value_inr <= -0.00
|   |   |   |   |--- numeric__price_tier <= -0.56
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__price_tier >  -0.56
|   |   |   |   |   |--- class: 0
|   |   |   |--- numeric__order_value_inr >  -0.00
|   |   |   |   |--- numeric__hour_sin <= -0.47
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__hour_sin >  -0.47
|   |   |   |   |   |--- class: 0
|   |   |--- categorical__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- numeric__rider_load >  0.36
|   |   |--- numeric__order_value_inr <= -0.16
|   |   |   |--- numeric__avg_prep_min <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__avg_prep_min >  0.05
|   |   |   |   |--- class: 0
|   |   |--- numeric__order_value_inr >  -0.16
|   |   |   |--- numeric__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- numeric__hour_cos >  -1.08
|   |   |   |   |--- numeric__items <= 0.22
|   |   |   |   |   |--- class: 0
|   |   |   |   |--- numeric__items >  0.22
|   |   |   |   |   |--- class: 0
```

The main splitting features include distance, rider load, payment mode and order value.

All terminal nodes in the extracted rules predict class 0 (not cancelled). The model nevertheless produces varying cancellation probabilities, allowing it to rank orders by risk and achieve a PR-AUC of 0.2132 despite not predicting any positive classes at the default 0.5 threshold.

## 6. Threshold Tuning by Business Cost

### Business Cost Definition

The project defines the following costs:

- False Negative (FN): INR 120 — an actual cancellation that was not flagged.
- False Positive (FP): INR 15 — a successful order incorrectly flagged for intervention.

The objective is to minimise the expected operational cost per 1,000 orders.

### Out-of-Fold Predictions

Out-of-fold (OOF) predicted probabilities were generated using stratified 5-fold cross-validation on the training dataset.

Each training observation received a prediction from a model that had not been trained on that observation. These predictions were used for threshold selection without using the test set.

A total of 9,568 OOF predictions were generated.

### Threshold Selection

Thresholds ranging from 0.05 to 0.95, in increments of 0.01, were evaluated.

The cost was calculated using:

Cost = (120 × FN + 15 × FP) / Number of Orders × 1000

The threshold with the lowest estimated business cost was selected.

| Metric | Result |
|---|---:|
| Selected threshold | 0.12 |
| False Negatives | 323 |
| False Positives | 1,061 |
| Cost per 1,000 orders | INR 5,714.36 |

### Test Set Evaluation

The selected threshold was evaluated on the untouched test set and compared against the default threshold of 0.50.

| Metric | Threshold 0.12 | Threshold 0.50 |
|---|---:|---:|
| True Negatives | 1,974 | 2,227 |
| False Positives | 261 | 8 |
| False Negatives | 72 | 144 |
| True Positives | 85 | 13 |
| Precision | 0.2457 | 0.6190 |
| Recall | 0.5414 | 0.0828 |
| Cost per 1,000 orders | INR 5,248.75 | INR 7,274.25 |

### Business Interpretation

Lowering the classification threshold from 0.50 to 0.12 increased recall from 8.28% to 54.14%, allowing the model to identify substantially more potential cancellations.

This came at the expense of precision, which decreased from 61.90% to 24.57%, resulting in more false-positive alerts and additional intervention calls.

However, the business cost decreased by INR 2,025.50 per 1,000 orders, approximately 27.85%, making 0.12 the more cost-effective operating threshold.

### Saved Threshold

The selected threshold and associated business costs were saved in:

`models/cancel_threshold.json`

The threshold was selected exclusively using training OOF predictions. The test set was used only for final evaluation.

## 7. SHAP Explainability

### 7.1 Model Selection and Methodology

Since Logistic Regression achieved the highest mean PR-AUC during cross-validation, XGBoost was fitted separately for this explainability task.

SHAP (SHapley Additive exPlanations) with TreeExplainer was used to understand the XGBoost model's predictions.

SHAP values were calculated for all 2,392 test orders across 32 transformed features.

The base value was **-0.0005305189**.

SHAP values represent each feature's contribution to the model's raw output (log-odds margin). Positive values push predictions towards cancellation, while negative values push predictions away from cancellation.

### 7.2 Global Feature Importance

The five most influential features were identified using mean absolute SHAP values across the test dataset.

| Rank | Feature | Mean Absolute SHAP |
|---:|---|---:|
| 1 | Rider load | 0.471754 |
| 2 | Distance | 0.457892 |
| 3 | Order value | 0.441684 |
| 4 | Cash on delivery | 0.410242 |
| 5 | Promo used | 0.244832 |

Rider workload, delivery distance and order value were the three most influential features. Payment method and promotional usage also had substantial influence on cancellation-risk predictions.

Mean absolute SHAP measures the magnitude of a feature's influence, not its direction.

### 7.3 Individual Prediction Explanations

Three test orders were selected to represent different cancellation-risk levels.

| Order | Test Index | Cancellation Probability |
|---|---:|---:|
| Highest risk | 2245 | 94.64% |
| Median risk | 248 | 25.16% |
| Lowest risk | 1431 | 0.70% |

**Highest-risk order — 94.64%**

Base value: -0.000531

| Feature | SHAP Contribution |
|---|---:|
| Rider load | +1.921135 |
| Cash on delivery | +1.018441 |
| Order value | -0.236701 |

Plain-language explanation: High rider workload and cash-on-delivery payment significantly increased the predicted cancellation risk, despite order value slightly reducing it.

**Median-risk order — 25.16%**

Base value: -0.000531

| Feature | SHAP Contribution |
|---|---:|
| Cash on delivery | -0.427179 |
| Distance | -0.324512 |
| Order value | -0.137113 |

Plain-language explanation: Cash-on-delivery payment, delivery distance and order value collectively reduced the predicted cancellation risk.

**Lowest-risk order — 0.70%**

Base value: -0.000531

| Feature | SHAP Contribution |
|---|---:|
| Rider load | -1.284611 |
| Average preparation time | -1.178556 |
| Promo used | -0.865977 |

Plain-language explanation: Low rider workload, shorter average preparation time and promotional usage contributed to a very low predicted cancellation risk.

These explanations describe the model's reasoning and should not be interpreted as proof of real-world causation.

### 7.4 SHAP Additivity Verification

SHAP additivity was verified for all three selected orders.

The verification checks whether:

**Base value + Sum of SHAP contributions ≈ Model raw prediction**

The XGBoost raw prediction was obtained using `output_margin=True`, ensuring comparison in log-odds space rather than probability space.

| Order | Reconstructed Output | Actual Raw Output | Absolute Difference |
|---|---:|---:|---:|
| Highest risk | 2.87022877 | 2.87022734 | 0.0000014305 |
| Median risk | -1.09001112 | -1.09001195 | 0.0000008345 |
| Lowest risk | -4.95535421 | -4.95535469 | 0.0000004768 |

The required tolerance was 0.0001. All three checks passed successfully.

This confirms that the SHAP contributions accurately reconstruct the XGBoost model's raw predictions within the required numerical tolerance.