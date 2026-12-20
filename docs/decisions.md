# Architecture and Model Decisions

This document records important technical and operational decisions made during the Zomato Order Intelligence Platform project.

## 1. Decision Records

### Decision 1: Use XGBoost for ETA Prediction

**Context:**  
Multiple regression approaches were evaluated for delivery-time prediction. The final XGBoost model achieved a substantially lower test RMSE than the baseline and met the required improvement target.

**Decision:**  
Use the XGBoost regression pipeline as the final ETA prediction model.

**Consequence:**  
The model provides more accurate delivery-time estimates than the baseline. However, its predictions must be monitored across cities and distance bands because performance varies between segments.

### Decision 2: Use Logistic Regression for Cancellation-Risk Prediction

**Context:**  
Several approaches were compared using stratified cross-validation. Cancellation is a rare event, so precision-recall AUC was used as the primary model-selection metric.

**Decision:**  
Use the Logistic Regression pipeline as the final cancellation-risk model.

**Consequence:**  
The model provides a relatively lightweight and interpretable classifier. Its performance must be monitored because cancellation patterns and class imbalance may change.

### Decision 3: Use a Cost-Based Cancellation Threshold

**Context:**  
False negatives and false positives have different business costs. A missed cancellation costs INR 120, while an unnecessary proactive confirmation costs INR 15.

**Decision:**  
Use a probability threshold of 0.12, selected through validation-based cost analysis, instead of relying on the default threshold of 0.50.

**Consequence:**  
The model identifies more potentially cancelled orders and reduces the estimated business cost compared with the default threshold. This also increases the number of completed orders that may be unnecessarily flagged.

### Decision 4: Use a Shared Feature-Engineering Pipeline

**Context:**  
Training and inference must apply identical feature transformations. Reimplementing preprocessing separately during API inference could introduce inconsistencies.

**Decision:**  
Keep feature engineering and preprocessing inside the saved model pipelines and reuse the same feature-building logic during serving.

**Consequence:**  
The training and API prediction paths remain consistent. Changes to feature engineering must be reflected in the pipeline and tested before deployment.

### Decision 5: Exclude Identifiers and Raw Request Data from Prediction Logs

**Context:**  
Operational monitoring requires prediction outcomes, model versions and latency information, but storing customer or order identifiers is unnecessary for these monitoring objectives.

**Decision:**  
Do not store customer, order or restaurant identifiers or raw request bodies in prediction logs.

**Consequence:**  
Monitoring can be performed using operational metadata while reducing the amount of potentially identifying information retained in logs.

### Decision 6: Use Drift Alerts to Trigger Investigation

**Context:**  
Changes in input distributions can indicate that production data differs from the training data. Drift alone does not establish that model performance has deteriorated.

**Decision:**  
Use PSI-based drift monitoring and investigate features exceeding the defined threshold. Do not trigger automatic retraining based only on drift.

**Consequence:**  
Retraining decisions are based on validated distribution changes and model performance on recent labelled data, reducing unnecessary retraining.

---

## 2. Risk Register

| Risk | Potential Impact | Mitigation | Monitoring / Response |
|---|---|---|---|
| Input data drift | Model predictions may become less reliable | Monitor feature distributions using KS and PSI | Investigate drift alerts and evaluate recent labelled data |
| ETA prediction errors | Customers may receive inaccurate delivery estimates | Monitor RMSE and errors across cities and distance bands | Review segment-level performance |
| Cancellation model false negatives | Cancelled orders may not receive proactive attention | Use the validation-selected threshold of 0.12 | Monitor recall and missed cancellations |
| Cancellation model false positives | Completed orders may receive unnecessary confirmation calls | Monitor precision and operational costs | Review flagged-order outcomes |
| City-level performance disparities | Some cities may receive disproportionately different flag rates | Review data quality and segment-level metrics | Reassess fairness metrics periodically |
| Sensitive information in logs | Unnecessary exposure of identifying information | Exclude identifiers and raw request bodies | Review logging fields and access controls |
| Model artifact compromise | Loading an untrusted model could execute malicious code | Load artifacts only from trusted sources | Restrict artifact access and verify provenance |
| API or dependency failure | Prediction service may become unavailable | Use pinned dependencies and API checks | Monitor health endpoint and application errors |

## 3. Review Policy

These decisions and risks should be reviewed when:

- New training data becomes available.
- Input distributions or business conditions change.
- Model performance deteriorates.
- Fairness or privacy concerns are identified.
- Model pipelines or serving components are updated.