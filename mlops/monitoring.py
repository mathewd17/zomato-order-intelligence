import json
import time
import sys

from pathlib import Path
from datetime import datetime, timezone
from collections import deque


# Project paths
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LOG_PATH = ROOT / "logs" / "predictions.jsonl"


# Monitoring metrics
total_predictions = 0
total_errors = 0
cancel_flags = deque(maxlen=100)
latencies = deque(maxlen=100)


# Record request latency
def record_latency(latency_ms):
    latencies.append(latency_ms)


# Calculate monitoring summary
def get_metrics():

    flagged_share = (
        sum(cancel_flags) / len(cancel_flags)
        if cancel_flags else 0
    )

    latency_values = list(latencies)

    return {
        "total_predictions": total_predictions,
        "total_errors": total_errors,
        "cancel_flagged_share_last_100": flagged_share,
        "latency_p50_ms": (
            float(sorted(latency_values)[int(len(latency_values) * 0.50)])
            if latency_values else 0
        ),
        "latency_p95_ms": (
            float(sorted(latency_values)[min(int(len(latency_values) * 0.95), len(latency_values) - 1)])
            if latency_values else 0
        ),
        "latency_p99_ms": (
            float(sorted(latency_values)[min(int(len(latency_values) * 0.99), len(latency_values) - 1)])
            if latency_values else 0
        )
    }


# Write structured prediction log
def log_prediction(endpoint, prediction, confidence, latency_ms, model_version="1.0"):

    global total_predictions

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "endpoint": endpoint,
        "prediction": prediction,
        "confidence": confidence,
        "latency_ms": round(latency_ms, 2)
    }

    with open(LOG_PATH, "a", encoding="utf-8") as file:
        file.write(json.dumps(entry) + "\n")

    total_predictions += 1
    record_latency(latency_ms)


# Record failed requests
def record_error():
    global total_errors
    total_errors += 1


# Track cancellation flag rate
def record_cancel_flag(flag):
    cancel_flags.append(int(flag))