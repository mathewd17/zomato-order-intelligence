import json
import joblib
import pandas as pd
import numpy as np
import sys

from pathlib import Path
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Load model, threshold and test data
model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

with open(ROOT / "models" / "cancel_threshold.json", "r") as file:
    threshold_config = json.load(file)

threshold = threshold_config["threshold"]

test_df = pd.read_csv(ROOT / "data" / "test.csv")

# Generate cancellation probabilities and predictions
X = test_df.drop(columns=["cancelled", "refund_issued", "delivery_time_min"])
y = test_df["cancelled"]

probabilities = model.predict_proba(X)[:, 1]
predictions = (probabilities >= threshold).astype(int)

test_df["actual"] = y
test_df["predicted"] = predictions

# Calculate fairness metrics for each city
city_results = []

for city, group in test_df.groupby("city"):

    tn, fp, fn, tp = confusion_matrix(
        group["actual"],
        group["predicted"],
        labels=[0, 1]
    ).ravel()

    selection_rate = group["predicted"].mean()

    true_positive_rate = (
        tp / (tp + fn) if (tp + fn) > 0 else 0
    )

    false_positive_rate = (
        fp / (fp + tn) if (fp + tn) > 0 else 0
    )

    precision = (
        tp / (tp + fp) if (tp + fp) > 0 else 0
    )

    city_results.append({
        "city": city,
        "orders": len(group),
        "actual_cancellations": tp + fn,
        "flagged_orders": tp + fp,
        "selection_rate": selection_rate,
        "true_positive_rate": true_positive_rate,
        "false_positive_rate": false_positive_rate,
        "precision": precision
    })

results = pd.DataFrame(city_results)

# Calculate overall fairness measures
demographic_parity_difference = (
    results["selection_rate"].max()
    - results["selection_rate"].min()
)

equal_opportunity_difference = (
    results["true_positive_rate"].max()
    - results["true_positive_rate"].min()
)

selection_ratio = (
    results["selection_rate"].min()
    / results["selection_rate"].max()
    if results["selection_rate"].max() > 0 else 0
)

# Display results
print("\nFAIRNESS ANALYSIS")
print(f"Selected cancellation threshold: {threshold}")

print("\nCity-wise metrics:")
print(results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nOverall fairness measures:")
print(f"Demographic parity difference: {demographic_parity_difference:.4f}")
print(f"Equal opportunity difference: {equal_opportunity_difference:.4f}")
print(f"Selection ratio: {selection_ratio:.4f}")

print(
    "Selection ratio flag:",
    "FLAGGED" if selection_ratio < 0.80 else "NOT FLAGGED"
)

# Save results
results.to_csv(ROOT / "reports" / "partE_fairness_by_city.csv", index=False)

print("\nResults saved to reports/partE_fairness_by_city.csv")