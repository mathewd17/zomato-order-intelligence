# Verification Log

## 1: API Verification

**Command:**

```powershell
python tests/api_checks.py
```

**Result:** All API checks passed successfully.

- All five tested endpoints returned HTTP 200.
- Invalid request correctly returned HTTP 422.
- API predictions matched offline pipeline predictions for five test records.
- Support prompt-injection attempt was refused.

---

## 2: Docker Verification

### Image Build

**Command:**

```powershell
docker build -t zomato-order-intelligence .
```

**Result:** Docker image built successfully.

### Container Execution

**Command:**

```powershell
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence
```

**Result:** Container started successfully.

### Health Check

**Command:**

```powershell
curl.exe -v http://127.0.0.1:8000/health
```

**HTTP Status:** `200 OK`

**Response:**

```json
{"status":"ok"}
```

Uvicorn started successfully and FastAPI application startup completed.

---

## 3: Release Gates Verification

### Successful Release-Gate Run

**Command:**

```powershell
python mlops/pipeline_gates.py
```

**Output:**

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

### Deliberately Failing Release-Gate Run

A temporary copy of the training dataset was created with an additional constant feature:

- File: `data/train_bad.csv`
- Added column: `deliberate_constant_feature`
- Value: `1` for every record.

**Command:**

```powershell
python mlops/pipeline_gates.py data/train_bad.csv
```

**Output:**

```text
Data-quality gate: FAIL
- Constant columns found in training data: ['deliberate_constant_feature']
Model-performance gate: PASS
Output gate: PASS
RELEASE STATUS: FAIL
```

The data-quality gate detected the constant feature and the overall release failed.

The temporary dataset was deleted after verification. The original `data/train.csv` remained unchanged.

---

## 4: Structured Logging and Monitoring Verification

### Load Test

A load test was performed using `tests/load_test.py`.

Requests sent:

- 100 ETA prediction requests.
- 100 cancellation-risk prediction requests.

**Total requests: 200**

### Monitoring Output

| Metric | Result |
|---|---:|
| Total predictions | 200 |
| Total errors | 0 |
| Cancellation flagged share (last 100) | 18% |
| P50 latency | 12.04 ms |
| P95 latency | 17.03 ms |
| P99 latency | 20.90 ms |

Note: Latency percentiles are calculated over the most recent 100 requests using a rolling window.

### Sample Prediction Logs

The following are 20 sample entries from `logs/predictions.jsonl`:

```json
{"timestamp": "2026-12-20T16:03:19.025764+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 54.41, "confidence": null, "latency_ms": 11.97}
{"timestamp": "2026-12-20T16:03:19.040280+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.0289, "latency_ms": 12.03}
{"timestamp": "2026-12-20T16:03:19.055370+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 47.47, "confidence": null, "latency_ms": 11.69}
{"timestamp": "2026-12-20T16:03:19.070236+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.231, "latency_ms": 11.23}
{"timestamp": "2026-12-20T16:03:19.085341+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 43.79, "confidence": null, "latency_ms": 11.1}
{"timestamp": "2026-12-20T16:03:19.100081+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.0322, "latency_ms": 11.14}
{"timestamp": "2026-12-20T16:03:19.115242+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 62.23, "confidence": null, "latency_ms": 11.65}
{"timestamp": "2026-12-20T16:03:19.129607+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.1452, "latency_ms": 12.59}
{"timestamp": "2026-12-20T16:03:19.145290+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 74.64, "confidence": null, "latency_ms": 11.88}
{"timestamp": "2026-12-20T16:03:19.161278+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.0716, "latency_ms": 12.92}
{"timestamp": "2026-12-20T16:03:19.178048+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 43.7, "confidence": null, "latency_ms": 14.02}
{"timestamp": "2026-12-20T16:03:19.192796+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.0149, "latency_ms": 11.93}
{"timestamp": "2026-12-20T16:03:19.208177+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 40.87, "confidence": null, "latency_ms": 12.41}
{"timestamp": "2026-12-20T16:03:19.224676+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.0357, "latency_ms": 12.93}
{"timestamp": "2026-12-20T16:03:19.240558+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 38.2, "confidence": null, "latency_ms": 12.39}
{"timestamp": "2026-12-20T16:03:19.254690+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.0104, "latency_ms": 11.29}
{"timestamp": "2026-12-20T16:03:19.270330+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 54.45, "confidence": null, "latency_ms": 11.59}
{"timestamp": "2026-12-20T16:03:19.283586+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.0138, "latency_ms": 11.12}
{"timestamp": "2026-12-20T16:03:19.299013+00:00", "model_version": "1.0", "endpoint": "/predict/eta", "prediction": 43.3, "confidence": null, "latency_ms": 12.04}
{"timestamp": "2026-12-20T16:03:19.314508+00:00", "model_version": "1.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.0422, "latency_ms": 12.63}
```

---

## 5: Drift Detection Verification

### Normal Dataset Comparison

**Reference dataset:** `data/train.csv`  
**Comparison dataset:** `data/test.csv`

**Results:**

| Feature | KS statistic | KS p-value | PSI | Actual bins |
|---|---:|---:|---:|---:|
| items | 0.008048 | 0.999620 | 0.000893 | 6 |
| order_value_inr | 0.013273 | 0.886114 | 0.001771 | 10 |
| distance_km | 0.014177 | 0.847073 | 0.002543 | 10 |
| prep_time_min | 0.014361 | 0.832381 | 0.002466 | 10 |
| rider_load | 0.004769 | 1.000000 | 0.000664 | 5 |
| promo_used | 0.008048 | 0.999620 | 0.000000 | 1 |

**Weather PSI:** `0.0007`

### Artificially Shifted Dataset Comparison

The test dataset was modified as follows:

- Increased `distance_km` by 4 km.
- Relabelled weather categories to make `heavy_rain` account for 598 records (25% of 2,392 records).
- Random seed: 42.

**Results:**

| Feature | KS statistic | KS p-value | PSI | Actual bins |
|---|---:|---:|---:|---:|
| items | 0.008048 | 0.999620 | 0.000893 | 6 |
| order_value_inr | 0.013273 | 0.886114 | 0.001771 | 10 |
| distance_km | 0.617845 | 3.409053e-321 | 4.902948 | 10 |
| prep_time_min | 0.014361 | 0.832381 | 0.002466 | 10 |
| rider_load | 0.004769 | 1.000000 | 0.000664 | 5 |
| promo_used | 0.008048 | 0.999620 | 0.000000 | 1 |

**Weather PSI:** `0.2326`

The shifted dataset produced PSI values above 0.20 for `distance_km` and weather. The normal dataset did not produce any PSI values above 0.20.