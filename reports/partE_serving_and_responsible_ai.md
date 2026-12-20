# Serving, MLOps, Monitoring and Responsible AI

## 1: API Serving

### 1.1 Objective

The objective was to expose the trained ETA regression model, cancellation-risk classifier and customer support assistant through a FastAPI application.

The API ensures that the same trained pipelines and feature-engineering logic used during offline training are used during inference.

### 1.2 Application Architecture

The FastAPI application is implemented in `app/main.py`.

Supporting components:

- `app/schemas.py` — Pydantic request validation.
- `mlops/monitoring.py` — prediction logging and monitoring metrics.
- `guardrails/input_guard.py` — input guardrail checks.
- `guardrails/output_guard.py` — output sanitisation.
- `scripts/partD_retrieval.py` — support assistant retrieval and language model functionality.
- `models/` — saved ETA and cancellation-risk pipelines and threshold configuration.

The trained pipelines are loaded once during application startup rather than being loaded for every prediction request.

Both saved pipelines contain the `build_features` function as their first pipeline step, with the training-set restaurant frequency counts embedded in the saved transformation.

This ensures consistency between training and serving.

### 1.3 API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Returns a welcome message |
| GET | `/health` | Checks API health |
| GET | `/info` | Returns model names, versions and feature information |
| POST | `/predict/eta` | Predicts delivery time |
| POST | `/predict/cancel-risk` | Predicts cancellation probability and risk flag |
| POST | `/support/ask` | Handles customer support questions using the Part D support assistant |
| GET | `/monitoring` | Exposes prediction and latency monitoring metrics |

### 1.4 Request Validation

Pydantic models were implemented in `app/schemas.py`.

Validation includes:

- `items` must be at least 1.
- `weather` must be one of `clear`, `rain` or `heavy_rain`.
- `promo_used` and `is_value_outlier` must be binary values.
- Support questions cannot be empty.

Invalid requests are rejected with HTTP 422.

### 1.5 Prediction Behaviour

**ETA prediction**

The `/predict/eta` endpoint returns:

- `eta_minutes`
- `model_version`

**Cancellation-risk prediction**

The `/predict/cancel-risk` endpoint returns:

- `cancel_probability`
- `flag`
- `threshold`
- `model_version`

The cancellation flag is determined using the saved threshold of 0.12 rather than the default classification threshold of 0.50.

**Support assistant**

The `/support/ask` endpoint integrates:

- Part D input guardrails.
- Retrieval functionality.
- Similarity-threshold checks.
- Output sanitisation.

It returns the generated answer, refusal status, retrieved sources and guardrail decisions.

---

## 2: Packaging and Containerisation

### 2.1 Dependency Management

A pinned `requirements.txt` was created to specify the project dependencies and their versions.

The dependency list includes packages required for:

- Data processing.
- Machine learning.
- Deep learning and NLP.
- Vector database operations.
- API serving.
- Request validation and testing.

The PyTorch CPU package index was included in the Docker installation command to avoid installing unnecessary CUDA libraries.

### 2.2 Git Ignore

The `.gitignore` file excludes:

- Python cache files and directories.
- Virtual environments.
- Environment files containing secrets.
- ChromaDB persistent storage.
- Runtime prediction logs.
- Local VS Code settings.

Prediction logs and the ChromaDB persistent store are therefore not committed to the repository.

### 2.3 Docker Configuration

The `.dockerignore` file excludes Git files, virtual environments, Python cache, environment files, development settings, runtime logs and experiment files.

The Dockerfile uses:

- `python:3.12-slim` as its base image.
- `/app` as the working directory.
- Dependency installation before copying application code to support Docker layer caching.
- CPU-only PyTorch installation.
- Uvicorn to serve the FastAPI application on port 8000.

### 2.4 Docker Verification

Docker was successfully built and executed locally.

**Build command:**

```powershell
docker build -t zomato-order-intelligence .
```

**Run command:**

```powershell
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence
```

The Docker image was approximately 3.7 GB.

The container started successfully and Uvicorn reported that the application startup was complete.

The health endpoint returned:

```json
{
  "status": "ok"
}
```

---

## 3: Release Gates

### 3.1 Objective

Release gates were implemented in `mlops/pipeline_gates.py` to validate data quality, model performance and prediction outputs before allowing a release.

The script returns pass/fail results with reasons and exits with a non-zero status when a gate fails.

Three gates were implemented.

### 3.2 Data-Quality Gate

The data-quality gate checks:

1. No missing values remain after pipeline preprocessing and imputation.
2. The expected transformed feature count is maintained.
3. The cancellation target is binary.
4. No constant feature is present.
5. The minority-class share is at least 5%.

Expected transformed feature counts:

| Model | Expected feature count |
|---|---:|
| ETA regression | 37 |
| Cancellation-risk classifier | 32 |

The minority-class requirement is configurable because naturally rare events may have a prevalence below 5%. In such cases, the threshold should be relaxed based on the problem's characteristics rather than automatically rejecting the data.

### 3.3 Model-Performance Gate

The model-performance gate checks:

**ETA regression**

The test RMSE must be at least 30% lower than the baseline RMSE.

**Cancellation-risk classification**

The Precision-Recall AUC must be at least twice the positive-class rate.

Predicted cancellation probabilities must not contain NaN values.

### 3.4 Output Gate

The output gate checks:

- Cancellation predictions contain only 0 or 1.
- All ETA predictions are positive.

### 3.5 Successful Release-Gate Run

Command:

```powershell
python mlops/pipeline_gates.py
```

Results:

| Metric | Result |
|---|---:|
| ETA baseline RMSE | 14.7496 |
| ETA model RMSE | 4.9732 |
| Cancellation PR-AUC | 0.3278 |
| Cancellation positive rate | 0.0656 |

Output:

```text
Zomato Order Intelligence — Release Gates
Data-quality gate: PASS
Model metrics:
ETA baseline RMSE: 14.7496
ETA model RMSE: 4.9732
Cancellation PR-AUC: 0.3278
Cancellation positive rate: 0.0656
Model-performance gate: PASS
Output gate: PASS
RELEASE STATUS: PASS
```

The ETA model achieved approximately 66.28% improvement over the baseline RMSE, exceeding the required 30% improvement.

The cancellation PR-AUC also exceeded twice the positive-class rate.

All three gates passed.

### 3.6 Deliberately Failing Release-Gate Run

A copy of the training dataset was created with an additional constant feature column named `deliberate_constant_feature`.

The modified dataset was passed to the release-gate script to verify that the data-quality gate detects constant columns.

Command:

```powershell
python mlops/pipeline_gates.py data/train_bad.csv
```

Output:

```text
Data-quality gate: FAIL
- Constant columns found in training data: ['deliberate_constant_feature']
Model-performance gate: PASS
Output gate: PASS
RELEASE STATUS: FAIL
```

The data-quality gate correctly detected the constant feature and failed.

The model-performance and output gates continued executing and passed.

The overall release status was FAIL, and the script returned a non-zero exit status.

The temporary modified dataset was deleted after verification.

---

## 4: Structured Logging and Monitoring

### 4.1 Objective

Structured logging and monitoring were implemented to observe API prediction activity, errors and response latency.

The implementation is in `mlops/monitoring.py`.

### 4.2 Structured Prediction Logging

Every successful ETA and cancellation-risk prediction writes a JSON record to:

`logs/predictions.jsonl`

Each record contains:

- UTC timestamp.
- Model version.
- API endpoint.
- Prediction.
- Confidence.
- Latency in milliseconds.

Raw request bodies, personal information and keys are not recorded.

The prediction log file is excluded from Git using `.gitignore`.

### 4.3 Monitoring Metrics

The monitoring implementation maintains three types of metrics:

| Metric type | Metric | Description |
|---|---|---|
| Counter | Total predictions | Number of successful prediction requests |
| Counter | Total errors | Number of prediction errors |
| Gauge | Cancellation flagged share | Share of the last 100 cancellation predictions that were flagged |
| Distribution | Prediction latency | Recent prediction latency measurements |

The monitoring metrics are exposed through the `/monitoring` endpoint.

### 4.4 Load Test

A load-test script was created at:

`tests/load_test.py`

It reads 100 records from `data/test.csv`, selects records with complete API input fields and sends:

- 100 ETA prediction requests.
- 100 cancellation-risk prediction requests.

Total requests: 200.

### 4.5 Monitoring Results

All 200 simulated prediction requests completed successfully.

| Metric | Result |
|---|---:|
| Total predictions | 200 |
| Total errors | 0 |
| Cancellation flagged share (last 100) | 18% |
| P50 latency | 12.04 ms |
| P95 latency | 17.03 ms |
| P99 latency | 20.90 ms |

The latency percentiles are calculated over the most recent 100 requests using a rolling window.

P99 latency is important because it represents the response time experienced by the slowest 1% of requests. Average latency can hide occasional slow responses that negatively affect user experience.

### 4.6 Sample Prediction Logs

Twenty sample JSONL records were extracted from `logs/predictions.jsonl`.

The sample records contain the required timestamp, model version, endpoint, prediction, confidence and latency fields.

The actual 20 sample records are included in `docs/verification_log.md`.

---

## 5: Drift Detection

### 5.1 Objective

Drift detection was implemented in `mlops/drift.py` to identify changes in incoming data distributions compared with the training dataset.

Two statistical methods were used:

1. Kolmogorov–Smirnov (KS) two-sample test.
2. Population Stability Index (PSI).

The training dataset was used as the reference distribution.

### 5.2 Datasets

| Dataset | Rows | Purpose |
|---|---:|---|
| `data/train.csv` | 9,568 | Reference dataset |
| `data/test.csv` | 2,392 | Normal comparison dataset |
| Shifted test dataset | 2,392 | Artificially modified comparison dataset |

### 5.3 Features Monitored

Six numerical input features were monitored:

- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- promo_used

Weather was monitored separately as a categorical feature.

`prep_time_min` and `rider_load` are monitored as operational input variables even though they were excluded from the final model feature set in the Part B leakage assessment.

Missing numerical values are ignored during KS and PSI calculations.

Missing weather values are treated as a separate category.

The training dataset contains 193 missing weather observations, while the test dataset contains 46.

### 5.4 KS Test

The two-sample Kolmogorov–Smirnov test compares the empirical distributions of the reference and actual datasets.

It returns:

- KS statistic.
- KS p-value.

A larger KS statistic indicates a greater difference between the two empirical distributions.

### 5.5 PSI Calculation

PSI measures the change in the distribution of a feature between the reference and actual datasets.

The calculation uses:

`PSI = Σ (Actual Share - Expected Share) × ln(Actual Share / Expected Share)`

The numerical PSI implementation uses up to 10 bins.

Bin edges are determined using reference-data quantiles.

Duplicate quantile edges are removed for features with fewer distinct values.

A smoothing value of 0.0001 is added to empty bins.

The actual number of bins used is reported for every numerical feature.

Weather PSI is calculated using four categories:

- clear
- rain
- heavy_rain
- missing

### 5.6 PSI Interpretation

| PSI | Interpretation |
|---|---|
| Below 0.10 | No significant drift |
| 0.10 to 0.20 | Monitor |
| Above 0.20 | Significant drift |

### 5.7 Normal Test Dataset Results

The training dataset was compared against the original test dataset.

| Feature | KS statistic | KS p-value | PSI | Actual bins | Drift status |
|---|---:|---:|---:|---:|---|
| items | 0.008048 | 0.999620 | 0.000893 | 6 | No drift |
| order_value_inr | 0.013273 | 0.886114 | 0.001771 | 10 | No drift |
| distance_km | 0.014177 | 0.847073 | 0.002543 | 10 | No drift |
| prep_time_min | 0.014361 | 0.832381 | 0.002466 | 10 | No drift |
| rider_load | 0.004769 | 1.000000 | 0.000664 | 5 | No drift |
| promo_used | 0.008048 | 0.999620 | 0.000000 | 1 | No drift |

Weather PSI: **0.0007**

All numerical and categorical features have PSI values below 0.10.

No significant distribution drift was detected between the training and normal test datasets.

### 5.8 Artificially Shifted Dataset

To verify that the drift detection implementation identifies deliberate distribution changes, an artificially shifted copy of the test dataset was created.

Two changes were introduced:

1. `distance_km` was increased by 4 km for every record.
2. Weather categories were relabelled as `heavy_rain` until the heavy-rain category reached 598 records, representing 25% of the complete test dataset.

Rows of every other weather category, including missing weather values, were eligible for relabelling.

Random seed: 42.

The resulting heavy-rain count was 598 out of 2,392 records.

Heavy-rain share: 25%.

### 5.9 Shifted Dataset Results

| Feature | KS statistic | KS p-value | PSI | Actual bins | Drift status |
|---|---:|---:|---:|---:|---|
| items | 0.008048 | 0.999620 | 0.000893 | 6 | No drift |
| order_value_inr | 0.013273 | 0.886114 | 0.001771 | 10 | No drift |
| distance_km | 0.617845 | 3.409053e-321 | 4.902948 | 10 | Significant drift |
| prep_time_min | 0.014361 | 0.832381 | 0.002466 | 10 | No drift |
| rider_load | 0.004769 | 1.000000 | 0.000664 | 5 | No drift |
| promo_used | 0.008048 | 0.999620 | 0.000000 | 1 | No drift |

Weather PSI: **0.2326**

### 5.10 Drift Interpretation

The artificial increase in distance produced a substantial distribution shift.

The `distance_km` PSI increased to 4.902948, well above the significant-drift threshold of 0.20.

The weather distribution also showed significant drift, with PSI reaching 0.2326 after increasing the heavy-rain proportion to 25%.

The other numerical features retained their original distributions and continued to show PSI values below 0.10.

The normal test comparison showed no significant drift, while the artificially shifted dataset correctly triggered drift detection for distance and weather.

The experiment therefore demonstrated that the implementation can identify deliberately introduced distribution changes.

### 5.11 Retraining Policy

A PSI above 0.20 triggers a significant-drift alert and an investigation of the affected feature. Model retraining should be considered after validating the distribution change against operational conditions and evaluating model performance on representative recent labelled data; drift alone does not automatically trigger retraining.

## 6. Responsible AI

### 6.1 Fairness Analysis

The cancellation-risk model was evaluated on the test dataset using the selected classification threshold of **0.12**.

Four metrics were calculated separately for each city:

- Selection rate
- True-positive rate
- False-positive rate
- Precision

#### City-wise Fairness Metrics

| City | Orders | Actual Cancellations | Flagged Orders | Selection Rate | True-Positive Rate | False-Positive Rate | Precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 76 | 0.1467 | 0.4545 | 0.1258 | 0.1974 |
| Delhi | 450 | 25 | 55 | 0.1222 | 0.4800 | 0.1012 | 0.2182 |
| Hyderabad | 426 | 29 | 58 | 0.1362 | 0.6552 | 0.0982 | 0.3276 |
| Mumbai | 525 | 29 | 96 | 0.1829 | 0.6207 | 0.1573 | 0.1875 |
| Pune | 473 | 41 | 61 | 0.1290 | 0.5122 | 0.0926 | 0.3443 |

#### Overall Fairness Measures

| Measure | Result | Interpretation |
|---|---:|---|
| Demographic parity difference | 0.0606 | Difference between highest and lowest city selection rates |
| Equal opportunity difference | 0.2006 | Difference between highest and lowest city true-positive rates |
| Selection ratio | 0.6684 | Below 0.80; flagged |

The selection ratio indicates that the lowest city selection rate is approximately 66.84% of the highest city selection rate.

Mumbai has the highest selection rate (18.29%), whereas Delhi has the lowest (12.22%). Hyderabad achieves the highest true-positive rate (65.52%), while Bengaluru has the lowest (45.45%).

The results indicate differences in cancellation-risk detection across cities. However, the number of actual cancellations in each city is relatively small, ranging from 25 to 41. Consequently, these fairness metrics should be interpreted cautiously, as small changes in predictions can materially affect the results.

#### Proposed Mitigation

A potential mitigation is to investigate city-level data quality and representation and experiment with training-set reweighting to improve representation of under-detected groups.

The trade-off is that improving fairness across cities may reduce overall predictive performance or increase false positives. Any mitigation should therefore be evaluated against both fairness metrics and the business cost of incorrect predictions before deployment.

The city-wise fairness results were also saved to `reports/partE_fairness_by_city.csv` for further analysis and reference.

### 6.2 Privacy Assessment

#### Data Privacy Classification

All six generated CSV files and two generated JSON files were reviewed. Each column or key was classified as a direct identifier, quasi-identifier or non-identifying field.

| File | Column / Key | Classification | Reason |
|---|---|---|---|
| anomaly_truth.csv | order_id | Direct identifier | Uniquely references an order |
| customers.csv | customer_id | Direct identifier | Uniquely references a customer |
| customers.csv | city | Quasi-identifier | Location information |
| customers.csv | monthly_orders | Non-identifying | Aggregated activity metric |
| customers.csv | avg_order_value_inr | Non-identifying | Aggregated spending metric |
| customers.csv | promo_share | Non-identifying | Aggregated behavioural metric |
| customers.csv | late_night_share | Non-identifying | Aggregated behavioural metric |
| interactions.csv | user_id | Direct identifier | Uniquely references a user |
| interactions.csv | restaurant_id | Direct identifier | Uniquely references a restaurant |
| interactions.csv | rating | Non-identifying | Individual interaction rating |
| orders.csv | order_id | Direct identifier | Uniquely references an order |
| orders.csv | customer_id | Direct identifier | Uniquely references a customer |
| orders.csv | restaurant_id | Direct identifier | Uniquely references a restaurant |
| orders.csv | order_ts | Quasi-identifier | Timestamp can contribute to identification |
| orders.csv | city | Quasi-identifier | Location information |
| orders.csv | items | Non-identifying | Order characteristic |
| orders.csv | order_value_inr | Quasi-identifier | Unusual transaction values may narrow identification |
| orders.csv | distance_km | Non-identifying | Operational measurement |
| orders.csv | prep_time_min | Non-identifying | Operational measurement |
| orders.csv | rider_load | Non-identifying | Operational measurement |
| orders.csv | weather | Non-identifying | General environmental information |
| orders.csv | payment_mode | Quasi-identifier | Payment behaviour may contribute to profiling |
| orders.csv | promo_used | Non-identifying | Promotion indicator |
| orders.csv | delivery_time_min | Non-identifying | Delivery performance measurement |
| orders.csv | cancelled | Non-identifying | Order outcome |
| orders.csv | refund_issued | Non-identifying | Order outcome |
| restaurants.csv | restaurant_id | Direct identifier | Uniquely references a restaurant |
| restaurants.csv | cuisine | Non-identifying | Business category |
| restaurants.csv | rating | Non-identifying | Business rating |
| restaurants.csv | avg_prep_min | Non-identifying | Operational measurement |
| restaurants.csv | price_tier | Non-identifying | General business classification |
| tickets.csv | ticket_id | Direct identifier | Uniquely references a support ticket |
| tickets.csv | text | Quasi-identifier | Free text could contain identifying information |
| tickets.csv | category | Non-identifying | Support classification |
| golden_set.json | question | Quasi-identifier | Free text could contain identifying information |
| golden_set.json | expected_doc_id | Non-identifying | Reference to a knowledge-base document |
| help_center.json | doc_id | Non-identifying | Knowledge-base document reference |
| help_center.json | text | Non-identifying | General support documentation |

**Note:** The datasets are synthetic, so the identifiers do not reveal real customer identities. However, unique IDs are classified as direct identifiers because they allow records to be linked within the dataset.

#### Prediction Log Privacy Decision

The decision is **not to store customer, order or restaurant identifiers in prediction logs**.

The API only requires prediction results, model version, endpoint, confidence and latency for operational monitoring. Storing identifiers would introduce unnecessary privacy risks without providing additional monitoring value.

The structured prediction logs therefore exclude raw request bodies, personal information and identifiers.

**Privacy terminology:**

- **Pseudonymisation:** Replacing identifying information with artificial identifiers while retaining the possibility of re-identification using separately stored information.
- **Anonymisation:** Irreversibly removing identifying information so that an individual cannot reasonably be re-identified.

### 6.4 Human Oversight Policy

The cancellation-risk model supports operational decisions but does not independently determine customer actions. Orders are divided into three risk bands using the selected cost-based threshold of 0.12 and a higher-risk threshold of 0.50.

| Risk Band | Cancellation Probability | Expected Orders per 1,000 | Recommended Action | Cost Implication |
|---|---|---:|---|---|
| Low | Below 0.12 | 855.4 | No action | No proactive intervention cost. Some cancellations may remain undetected. |
| Medium | 0.12 to below 0.50 | 135.9 | Send a proactive confirmation message | Messaging and operational costs; may help prevent avoidable cancellations. |
| High | 0.50 or above | 8.8 | Human support call | Higher handling cost per order, but human intervention is prioritised for the highest predicted risks. |

The expected volumes were calculated using cancellation probabilities generated by the saved Logistic Regression pipeline on the test dataset and scaled to 1,000 orders.

The 0.12 boundary comes from the validation-based business cost sweep. The 0.50 boundary is used as a higher-risk escalation boundary to distinguish orders requiring human attention; it is an operational policy choice rather than a separately optimised threshold.

The expected order volumes are estimates based on the test-set distribution and may change as real-world order patterns change.

Human support teams should retain final judgement, and the model score should not be treated as proof that an order will be cancelled.