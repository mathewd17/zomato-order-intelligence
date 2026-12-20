from pathlib import Path
import sys
import json
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Load model, threshold and test data
model = joblib.load(ROOT / "models" / "cancel_pipeline.joblib")

with open(ROOT / "models" / "cancel_threshold.json") as file:
    threshold_config = json.load(file)

threshold = threshold_config["threshold"]

test = pd.read_csv(ROOT / "data" / "test.csv")

# Prepare features and predict cancellation probabilities
X_test = test.drop(
    columns=["cancelled", "refund_issued", "delivery_time_min"]
)

probabilities = model.predict_proba(X_test)[:, 1]

# Assign each order to a risk band
results = pd.DataFrame({"risk_probability": probabilities})

results["risk_band"] = results["risk_probability"].apply(
    lambda probability:
        "High" if probability >= 0.50
        else "Medium" if probability >= threshold
        else "Low"
)

# Calculate expected orders per 1,000
band_counts = results["risk_band"].value_counts()

print(f"Selected cost-based threshold: {threshold:.2f}")
print("\nRisk-band distribution per 1,000 orders:")

for band in ["Low", "Medium", "High"]:
    count = band_counts.get(band, 0)
    volume = count / len(results) * 1000

    print(f"{band}: {volume:.1f} orders")