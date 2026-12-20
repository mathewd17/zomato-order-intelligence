# Model Card: Order Cancellation-Risk Prediction

## 1. Model Overview

| Item | Details |
|---|---|
| Model name | Zomato Cancellation-Risk Prediction Model |
| Model type | Logistic Regression Classifier |
| Positive class | Order cancellation (`cancelled = 1`) |
| Framework | Scikit-learn |
| Model artifact | `models/cancel_pipeline.joblib` |
| Decision threshold | 0.12 |
| Evaluation dataset | `data/test.csv` |
| Test samples | 2,392 |

The model estimates the probability that an order will be cancelled. A probability at or above the selected threshold of 0.12 results in the order being flagged for proactive attention.

## 2. Intended Use

The model is intended to:

- Identify orders with an elevated cancellation risk.
- Help operations teams prioritise proactive confirmation and support.
- Support operational decisions aimed at reducing avoidable cancellations.

The prediction is a risk estimate, not a certainty that an order will be cancelled.

The model must not be used as the sole basis for automatically rejecting orders, penalising customers, or taking other consequential actions.

## 3. Training Data

The model was trained using the Part A training split.

| Item | Details |
|---|---:|
| Training rows | 9,568 |
| Non-cancelled orders | 8,942 |
| Cancelled orders | 626 |
| Cancellation rate | 6.54% |
| Test rows | 2,392 |
| Test cancellations | 157 |
| Test cancellation rate | 6.56% |

The positive class is relatively rare, making this an imbalanced classification problem.

The model uses the leak-free feature set and the preprocessing pipeline established during Part B.

The following columns were excluded because they are unavailable at order placement:

- `refund_issued`
- `delivery_time_min`

The saved pipeline includes the preprocessing steps required to transform incoming data consistently.

## 4. Model Performance

### Overall Test Performance

The final Logistic Regression model achieved the following results on the test set:

| Metric | Result |
|---|---:|
| PR-AUC | 0.3278 |
| Precision at threshold 0.12 | 0.2457 |
| Recall at threshold 0.12 | 0.5414 |
| F1-score at threshold 0.12 | 0.3373 |
| False negatives | 72 |
| False positives | 261 |
| True positives | 85 |
| True negatives | 1,974 |

The selected threshold of 0.12 was chosen using the validation-based cost analysis.

The business costs used were:

- False negative: INR 120 (a cancelled order that was not flagged).
- False positive: INR 15 (a completed order that was unnecessarily flagged).

At the selected threshold, the estimated cost was INR 5,248.75 per 1,000 orders, compared with INR 7,274.25 per 1,000 orders at the default threshold of 0.50.

### Performance by City

The following results show how the selected threshold behaves across cities:

| City | Orders | Actual Cancellations | Flagged Orders | Selection Rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 76 | 0.1467 | 0.4545 | 0.1258 | 0.1974 |
| Delhi | 450 | 25 | 55 | 0.1222 | 0.4800 | 0.1012 | 0.2182 |
| Hyderabad | 426 | 29 | 58 | 0.1362 | 0.6552 | 0.0982 | 0.3276 |
| Mumbai | 525 | 29 | 96 | 0.1829 | 0.6207 | 0.1573 | 0.1875 |
| Pune | 473 | 41 | 61 | 0.1290 | 0.5122 | 0.0926 | 0.3443 |

The results show differences in selection rates and true-positive rates across cities. Mumbai has the highest selection rate, while Hyderabad has the highest true-positive rate.

These differences should be investigated rather than assumed to reflect inherent differences between customers or cities.

The number of actual cancellations in each city is relatively small, so the segment-level metrics may be unstable.

## 5. Limitations

- The model was trained and evaluated on synthetic data, so its performance may not represent real-world cancellation behaviour.
- The cancellation class is relatively rare, which limits the number of positive examples available for training and evaluation.
- The model may perform differently across cities and operational conditions.
- A fixed probability threshold may not remain optimal if cancellation patterns or business costs change.
- The model does not establish why an order may be cancelled; its output is a risk estimate rather than an explanation of customer intent.

## 6. Ethical Considerations

### Fairness

City-level differences were observed in selection rates and true-positive rates.

The demographic parity difference was 0.0606, the equal opportunity difference was 0.2006, and the selection ratio was 0.6684.

The selection ratio is below the 0.80 reference threshold, indicating a potential disparity that requires investigation.

Possible mitigation includes reviewing data quality and representation across cities and testing training-set reweighting. Any mitigation should be evaluated for its effect on overall performance, false positives and false negatives before adoption.

### Human Oversight

The model should support operational teams rather than replace human judgement.

Higher-risk orders should receive proportionate attention, and consequential actions should not be taken solely from the model score.

### Privacy

Customer, order and restaurant identifiers should not be stored in prediction logs. Logs should contain only the information required for monitoring, such as model version, endpoint, prediction, confidence and latency.

## 7. Monitoring and Maintenance

The model should be monitored for:

- Changes in input feature distributions.
- Changes in cancellation rates.
- Prediction and latency behaviour.
- Differences in performance across cities.
- Changes in false-positive and false-negative costs.

A drift alert should trigger investigation. Retraining should only be considered after validating the change and evaluating model performance using recent labelled data.

## 8. Model Artifact and Security

| Item | Details |
|---|---|
| Artifact | `models/cancel_pipeline.joblib` |
| Format | Joblib |
| Model family | Logistic Regression |
| Selected threshold | 0.12 |
| Threshold configuration | `models/cancel_threshold.json` |

Model artifacts must only be loaded from trusted sources because loading an untrusted serialized model can execute malicious code.